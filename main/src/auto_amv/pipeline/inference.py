"""Shared model loading for ONNX Runtime and PyTorch."""
from __future__ import annotations

from auto_amv.core.portable import bundled_models_dir, replace_file

import ctypes
import gc
import hashlib
import http.client
import importlib
import importlib.util
import json
import logging
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_download_lock = threading.Lock()
_threads = 4
_cuda_ready: Optional[bool] = None
_dll_handles: list = []
_download_failures: dict[str, float] = {}
RETRY_DOWNLOAD_SEC = 300
# Pauses before each further attempt within one download.
DOWNLOAD_BACKOFF = (2.0, 5.0)
# One caller at a time uses the GPU for analysis models.
GPU_LOCK = threading.RLock()
MODEL_BASE_URL = "https://github.com/hesnon1220/video_analyze/releases/download"
CATALOG = Path(__file__).with_name("model_catalog.json")
_verified: dict[tuple, bool] = {}
_notes: ContextVar[Optional[list]] = ContextVar("auto_amv_notes", default=None)


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    size: int = 0
    license: str = ""
    # Converted weights live in a release of this project, whose host may be overridden.
    release: str = ""


DETECTOR_MODEL = ModelSpec(
    "yolox_nano.onnx",
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
)
SEPARATOR_MODEL = ModelSpec(
    "UVR-MDX-NET-Voc_FT.onnx",
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
    "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
)


@dataclass(frozen=True)
class ModelBundle:
    """One analysis model in the format this runtime executes."""
    name: str
    label: str
    backend: str
    files: tuple[ModelSpec, ...]
    gpu_memory: int = 0
    batch: int = 1
    network: str = ""
    half: bool = False


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


def _spec(entry: dict, license_name: str) -> ModelSpec:
    release = entry.get("release", "")
    url = entry.get("url") or f"{MODEL_BASE_URL}/{release}/{entry['file']}"
    return ModelSpec(entry["file"], url, entry["sha256"], int(entry.get("size") or 0), license_name, release)


def load_catalog(path: Path = CATALOG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def bundle(name: str, backend: str = "") -> ModelBundle:
    """The GPU runtime ships PyTorch and uses it wherever a PyTorch variant exists."""
    entry = load_catalog()[name]
    if not backend:
        backend = "torch" if "torch" in entry and torch_available() else "onnx"
    files = tuple(_spec(f, entry["license"]) for f in [*entry[backend], *entry.get("shared", [])])
    return ModelBundle(name, entry["label"], backend, files, int(entry.get("gpu_mb", 0)) << 20,
                       int(entry.get("batch", 1)), entry.get("network", ""), bool(entry.get("half")))


def model_base_url() -> str:
    value = os.environ.get("AUTO_AMV_MODEL_BASE_URL", "").strip().rstrip("/")
    if not value:
        return MODEL_BASE_URL
    parsed = urlparse(value)
    if parsed.scheme == "https" and parsed.netloc:
        return value
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return value
    logger.warning("ignoring invalid AUTO_AMV_MODEL_BASE_URL")
    return MODEL_BASE_URL


def download_url(spec: ModelSpec) -> str:
    return f"{model_base_url()}/{spec.release}/{spec.filename}" if spec.release else spec.url


@contextmanager
def collect_notes(notes: list):
    """Gather user-facing reasons for fallbacks during one job."""
    token = _notes.set(notes)
    try:
        yield notes
    finally:
        _notes.reset(token)


def note(message: str) -> None:
    logger.warning("%s", message)
    notes = _notes.get()
    if notes is not None and message not in notes:
        notes.append(message)


def set_threads(threads: int) -> None:
    global _threads
    _threads = max(1, int(threads or 1))


def disable_cuda() -> None:
    """Keep every inference path on the CPU for this run."""
    global _cuda_ready
    with _lock:
        _cuda_ready = False


def default_threads() -> int:
    return _threads


def runtime_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def _ort():
    # ONNX Runtime 1.32 on Linux starts its telemetry client on import.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime

    onnxruntime.set_default_logger_severity(3)
    if hasattr(onnxruntime, "disable_telemetry_events"):
        onnxruntime.disable_telemetry_events()
    return onnxruntime


def _cuda_device_count() -> int:
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int(0)
        if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return count.value
    except (OSError, AttributeError):
        return 0


def _nvidia_dirs() -> list[Path]:
    spec = importlib.util.find_spec("nvidia")
    roots = [Path(p) for p in (spec.submodule_search_locations or [])] if spec else []
    # CUDA 13 wheels on Windows keep their DLLs in nvidia/cu13/bin/x86_64.
    leaves = ("bin", "bin/x86_64") if sys.platform == "win32" else ("lib",)
    return [d for root in roots for leaf in leaves for d in sorted(root.glob(f"*/{leaf}")) if d.is_dir()]


def cuda_major() -> int:
    """Major CUDA version of the libraries shipped with this runtime, or 0 when unknown."""
    folders = _nvidia_dirs()
    for major in (13, 12):
        name = f"cublas64_{major}.dll" if sys.platform == "win32" else f"libcublas.so.{major}"
        if any((folder / name).is_file() for folder in folders):
            return major
    return 0


def _load_cuda_libraries() -> bool:
    folders = _nvidia_dirs()
    # The portable package must not pick up a CUDA toolkit installed on the host.
    bundled_only = bundled_models_dir() is not None
    if bundled_only and not folders:
        return False
    if sys.platform == "win32":
        for folder in folders:
            _dll_handles.append(os.add_dll_directory(str(folder)))
        if folders:
            os.environ["PATH"] = os.pathsep.join([*map(str, folders), os.environ.get("PATH", "")])
        major = cuda_major() or 13
        names = (f"cudart64_{major}.dll", f"cublasLt64_{major}.dll", f"cublas64_{major}.dll", "curand64_10.dll",
                 "cudnn64_9.dll")
        mode = 0
    else:
        major = cuda_major() or 13
        names = (f"libnvJitLink.so.{major}", f"libcudart.so.{major}", f"libcublasLt.so.{major}",
                 f"libcublas.so.{major}", f"libcufft.so.{major - 1}", "libcurand.so.10", "libcudnn.so.9")
        mode = ctypes.RTLD_GLOBAL
    required = {n for n in names if "cublas" in n or "cudnn" in n}
    loaded = set()
    for name in names:
        target = next((str(f / name) for f in folders if (f / name).is_file()), name)
        if bundled_only and target == name:
            continue
        try:
            ctypes.CDLL(target, mode=mode)
            loaded.add(name)
        except OSError:
            pass
    return required <= loaded


def preload_cuda() -> bool:
    """Load the bundled CUDA libraries once. False means inference should use the CPU."""
    global _cuda_ready
    with _lock:
        if _cuda_ready is None:
            try:
                cpu_package = bundled_models_dir() is not None and not _nvidia_dirs()
                _cuda_ready = not cpu_package and _cuda_device_count() > 0 and _load_cuda_libraries()
            except Exception:
                _cuda_ready = False
        return _cuda_ready


def cuda_available() -> bool:
    if not runtime_available() or not preload_cuda():
        return False
    try:
        return "CUDAExecutionProvider" in _ort().get_available_providers()
    except Exception:
        return False


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def cuda_free_memory() -> Optional[int]:
    """Free bytes on the first GPU, or None when unknown.

    NVML is used because CUDA's own query ignores other programs on Windows drivers.
    """
    try:
        nvml = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            return None
        try:
            handle, memory = ctypes.c_void_p(), _NvmlMemory()
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
                return None
            if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
                return None
            return int(memory.free)
        finally:
            nvml.nvmlShutdown()
    except (OSError, AttributeError):
        return None


def create_session(path: Path, device: str = "cpu", threads: int = 0, gpu_memory: int = 0,
                   gpu_min_memory: int = 0):
    """Open a model. Raises when CUDA was requested but cannot be used."""
    ort = _ort()
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, threads or _threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    from auto_amv.core.machine import active_guard

    guarded = active_guard() is not None
    if guarded and device != "cuda":
        # Idle worker threads should sleep instead of spinning.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers: list = ["CPUExecutionProvider"]
    if device == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA is unavailable")
        cuda_options = {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}
        if guarded and not gpu_memory:
            free = cuda_free_memory()
            if free is not None and free < 1024 ** 3:
                raise RuntimeError("not enough free GPU memory")
            cuda_options["gpu_mem_limit"] = str(1024 ** 3)
        if gpu_memory:
            free = cuda_free_memory()
            if free is not None and free < gpu_memory:
                if not gpu_min_memory or free < gpu_min_memory:
                    raise RuntimeError("not enough free GPU memory")
                cuda_options["cudnn_conv_algo_search"] = "DEFAULT"
                cuda_options["cudnn_conv_use_max_workspace"] = "0"
                gpu_memory = gpu_min_memory
            cuda_options["gpu_mem_limit"] = str(gpu_memory)
        providers.insert(0, ("CUDAExecutionProvider", cuda_options))
    # Reading bytes keeps non-ASCII Windows paths working.
    session = ort.InferenceSession(Path(path).read_bytes(), sess_options=options, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA provider failed to start")
    return session


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_model(spec: ModelSpec, folders: list[Path]) -> Optional[Path]:
    for folder in folders:
        path = Path(folder) / spec.filename
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def downloads_enabled() -> bool:
    return os.environ.get("AUTO_AMV_MODEL_DOWNLOAD", "true").strip().lower() not in {"0", "false", "no", "off"}


def model_available(spec: ModelSpec, folders: list[Path]) -> bool:
    """Whether the model is present or can be fetched on first use."""
    if not runtime_available():
        return False
    if find_model(spec, folders):
        return True
    failed = _download_failures.get(spec.filename)
    return downloads_enabled() and (failed is None or time.monotonic() - failed >= RETRY_DOWNLOAD_SEC)


def _tls_contexts() -> list[Optional[ssl.SSLContext]]:
    """Bundled roots first: an expired intermediate in the Windows store makes OpenSSL reject GitHub.
    The system store (None) remains for networks that inspect HTTPS with their own root."""
    try:
        import certifi
        return [ssl.create_default_context(cafile=certifi.where()), None]
    except (ImportError, OSError):
        return [None]


def _certificate_error(exc: BaseException) -> bool:
    return isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)


def _open_url(url: str, offset: int = 0):
    headers = {"User-Agent": "auto-amv"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    contexts = _tls_contexts() if url.startswith("https://") else [None]
    for index, context in enumerate(contexts):
        extra = {"context": context} if context is not None else {}
        try:
            return urllib.request.urlopen(request, timeout=30, **extra)
        except OSError as exc:
            if index + 1 == len(contexts) or not _certificate_error(exc):
                raise


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    if _certificate_error(exc):
        return False
    # Errors that name a file come from the disk, and waiting does not fix those.
    if isinstance(exc, OSError) and exc.filename is not None:
        return False
    return isinstance(exc, (OSError, http.client.HTTPException))


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _fetch(spec: ModelSpec, partial: Path, guard: Callable[[], None]) -> None:
    """Download into `partial`, resuming after a broken connection."""
    url = download_url(spec)
    received = 0
    for attempt in range(len(DOWNLOAD_BACKOFF) + 1):
        try:
            with _open_url(url, received) as response:
                headers = getattr(response, "headers", None) or {}
                if received and not (getattr(response, "status", 200) == 206
                                     and (headers.get("Content-Range") or "").startswith(f"bytes {received}-")):
                    received = 0
                length = headers.get("Content-Length") or ""
                expected = received + int(length) if length.isdigit() else 0
                with partial.open("ab" if received else "wb") as out:
                    while True:
                        guard()
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        if spec.size and received + len(chunk) > spec.size:
                            raise ValueError("model is larger than expected")
                        out.write(chunk)
                        received += len(chunk)
            # http.client reports a dropped connection as a plain end of data.
            if received < expected:
                raise ConnectionError("connection closed early")
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == len(DOWNLOAD_BACKOFF) or not _transient(exc):
                raise
            logger.info("model %s download interrupted (%s), retrying", spec.filename, _reason(exc))
            end = time.monotonic() + DOWNLOAD_BACKOFF[attempt]
            while (left := end - time.monotonic()) > 0:
                guard()
                time.sleep(min(left, 0.25))


class _Interrupted(Exception):
    def __init__(self, error: OSError):
        super().__init__(str(error))
        self.error = error


def ensure_model(
    spec: ModelSpec,
    folders: list[Path],
    target: Callable[[], Path],
    check: Optional[Callable[[], None]] = None,
) -> Optional[Path]:
    """Return a local model, downloading and verifying it on first use."""
    found = find_model(spec, folders)
    if found or not downloads_enabled():
        return found
    with _download_lock:
        found = find_model(spec, folders)
        if found:
            return found
        failed = _download_failures.get(spec.filename)
        if failed is not None and time.monotonic() - failed < RETRY_DOWNLOAD_SEC:
            return None
        partial: Optional[Path] = None
        interrupted = False

        def guard() -> None:
            nonlocal interrupted
            if check:
                try:
                    check()
                except BaseException as exc:
                    interrupted = True
                    # Keep _fetch from treating a timeout raised here as a network error.
                    if isinstance(exc, OSError):
                        raise _Interrupted(exc) from exc
                    raise

        try:
            folder = Path(target())
            folder.mkdir(parents=True, exist_ok=True)
            partial = folder / f".{spec.filename}.{os.getpid()}.part"
            logger.info("downloading model %s", spec.filename)
            _fetch(spec, partial, guard)
            if _sha256(partial) != spec.sha256:
                raise ValueError("model checksum mismatch")
            final = folder / spec.filename
            replace_file(partial, final)
            return final
        except _Interrupted as stop:
            raise stop.error
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            if interrupted:
                raise
            # Being offline is expected. A rejected certificate or a missing file is not.
            unexpected = _certificate_error(exc) or isinstance(exc, ValueError) or (
                isinstance(exc, urllib.error.HTTPError) and not _transient(exc))
            logger.warning("model %s download failed (%s)", spec.filename, _reason(exc),
                           extra={"report": unexpected})
            _download_failures[spec.filename] = time.monotonic()
            return None
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def verified(spec: ModelSpec, path: Path) -> bool:
    """Check a local file against its pinned checksum once per process."""
    try:
        stat = path.stat()
        if spec.size and stat.st_size != spec.size:
            return False
        key = (str(path), stat.st_size, stat.st_mtime_ns, spec.sha256)
        if key not in _verified:
            _verified[key] = _sha256(path) == spec.sha256
        return _verified[key]
    except OSError:
        return False


def bundle_available(model: ModelBundle, folders: list[Path]) -> bool:
    if model.backend == "torch" and not torch_available():
        return False
    return all(model_available(spec, folders) for spec in model.files)


def ensure_bundle(model: ModelBundle, config: Optional[dict] = None,
                  check: Optional[Callable[[], None]] = None) -> Optional[list[Path]]:
    """Verified local files of a model, downloading missing or damaged ones."""
    from auto_amv.pipeline.stems import onnx_model_directories, writable_model_directory

    folders = onnx_model_directories(config)
    paths = []
    for spec in model.files:
        found = find_model(spec, folders)
        if found is not None and not verified(spec, found):
            logger.warning("model %s is damaged", spec.filename)
            try:
                replace_file(found, found.with_name(found.name + ".broken"))
            except OSError:
                return None
        found = ensure_model(spec, folders, lambda: writable_model_directory(config), check)
        if found is None or not verified(spec, found):
            return None
        paths.append(found)
    return paths


def wants_gpu(config: Optional[dict]) -> bool:
    runtime = (config or {}).get("runtime") or {}
    return bool(runtime.get("enable_gpu", True)) and cuda_available()


def feature_on(config: Optional[dict], name: str) -> bool:
    from auto_amv.core.model_features import feature_enabled, feature_mode

    mode = feature_mode(config, name)
    return feature_enabled(config, name, wants_gpu(config) if mode == "auto" else False)


class OnnxModel:
    """Batched ONNX inference that retries on the CPU when the GPU fails."""

    backend = "onnx"

    def __init__(self, model: ModelBundle, path: Path, use_gpu: bool, threads: int = 0):
        self.model, self.path, self.threads = model, Path(path), threads
        self.cpu_batch = 1
        self.gpu_batch = max(1, model.batch)
        self.device = "cuda" if use_gpu else "cpu"
        try:
            self.session = self._open()
        except Exception as exc:
            if self.device == "cpu":
                raise
            logger.warning("%s could not start on GPU (%s)", model.name, type(exc).__name__)
            self._to_cpu()
        spec = self.session.get_inputs()[0]
        self.input = spec.name
        self.fixed = spec.shape[0] if isinstance(spec.shape[0], int) else 0

    def _open(self):
        memory = self.model.gpu_memory if self.device == "cuda" else 0
        return create_session(self.path, self.device, threads=self.threads, gpu_memory=memory,
                              gpu_min_memory=memory // 2)

    def _to_cpu(self) -> None:
        self.session = None
        gc.collect()
        self.device = "cpu"
        note(f"GPU 無法執行{self.model.label}，已改用 CPU")
        self.session = self._open()

    def _run(self, batch):
        """Output of the batch, or None when the caller should retry with a smaller one."""
        if self.device != "cuda":
            return self.session.run(None, {self.input: batch})[0]
        with GPU_LOCK:
            try:
                return self.session.run(None, {self.input: batch})[0]
            except Exception as exc:
                text = str(exc).lower()
                logger.warning("%s failed on GPU with batch %d (%s)", self.model.name, len(batch),
                               type(exc).__name__)
                if len(batch) > 1 and not self.fixed and any(
                        word in text for word in ("memory", "alloc", "arena")):
                    self.gpu_batch = len(batch) // 2
                    return None
                self._to_cpu()
        return self.session.run(None, {self.input: batch})[0]

    def run(self, inputs, check: Optional[Callable[[], None]] = None):
        import numpy as np

        outputs, at = [], 0
        while at < len(inputs):
            if check:
                check()
            step = self.fixed or (self.gpu_batch if self.device == "cuda" else self.cpu_batch)
            output = self._run(np.ascontiguousarray(inputs[at:at + step]))
            if output is None:
                continue
            outputs.append(output)
            at += step
        return np.concatenate(outputs) if len(outputs) > 1 else outputs[0]

    def close(self) -> None:
        self.session = None


def open_model(name: str, config: Optional[dict] = None, check: Optional[Callable[[], None]] = None,
               fallback: str = "基本方法") -> Optional[Any]:
    """Load an analysis model, or return None so the caller can use its fallback."""
    if check is None:
        from auto_amv.core.cancellation import check_cancelled as check
    try:
        model = bundle(name)
    except (OSError, KeyError, ValueError):
        logger.warning("unknown model %s", name)
        return None
    if model.backend == "onnx" and not runtime_available():
        return None
    from auto_amv.core.machine import can_load_model

    if not can_load_model(name, model.backend):
        note(f"可用記憶體不足，{model.label}已改用{fallback}")
        return None
    paths = ensure_bundle(model, config, check)
    if paths is None:
        if downloads_enabled():
            note(f"無法取得{model.label}模型，已改用{fallback}")
        return None
    try:
        if model.backend == "torch":
            from auto_amv.pipeline import torch_runtime

            loaded = torch_runtime.TorchModel(model, paths[0], wants_gpu(config))
        else:
            loaded = OnnxModel(model, paths[0], wants_gpu(config))
        loaded.paths = paths
        return loaded
    except Exception as exc:
        logger.warning("%s failed to load (%s: %s)", name, type(exc).__name__, exc, extra={"report": True})
        note(f"{model.label}模型無法載入，已改用{fallback}")
        return None


def model_expected(name: str, config: Optional[dict] = None) -> bool:
    """Cheap guess whether open_model() will succeed."""
    from auto_amv.core.machine import can_load_model
    from auto_amv.pipeline.stems import onnx_model_directories

    try:
        model = bundle(name)
    except (OSError, KeyError, ValueError):
        return False
    return can_load_model(name, model.backend) and bundle_available(model, onnx_model_directories(config))


def load_network(reference: str):
    module, _, attr = reference.partition(":")
    return getattr(importlib.import_module(f"auto_amv.pipeline.models.{module}"), attr)
