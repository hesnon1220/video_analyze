"""Shared ONNX Runtime and CUDA setup for detection, separation and recognition."""
from __future__ import annotations

from auto_amv.core.portable import bundled_models_dir, replace_file

import ctypes
import hashlib
import http.client
import importlib.util
import logging
import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_download_lock = threading.Lock()
_threads = 4
_cuda_ready: Optional[bool] = None
_dll_handles: list = []
_download_failures: dict[str, float] = {}
RETRY_DOWNLOAD_SEC = 300


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str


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
    leaf = "bin" if sys.platform == "win32" else "lib"
    return [d for root in roots for d in sorted(root.glob(f"*/{leaf}")) if d.is_dir()]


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
        names = ("cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll")
        mode = 0
    else:
        names = ("libnvJitLink.so.12", "libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12",
                 "libcufft.so.11", "libcurand.so.10", "libcudnn.so.9")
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
                except BaseException:
                    interrupted = True
                    raise

        try:
            folder = Path(target())
            folder.mkdir(parents=True, exist_ok=True)
            partial = folder / f".{spec.filename}.{os.getpid()}.part"
            logger.info("downloading model %s", spec.filename)
            request = urllib.request.Request(spec.url, headers={"User-Agent": "auto-amv"})
            with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as out:
                while True:
                    guard()
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if _sha256(partial) != spec.sha256:
                raise ValueError("model checksum mismatch")
            final = folder / spec.filename
            replace_file(partial, final)
            return final
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            if interrupted:
                raise
            logger.warning("model %s download failed (%s)", spec.filename, type(exc).__name__)
            _download_failures[spec.filename] = time.monotonic()
            return None
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
