from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from auto_amv.core.portable import bundled_models_dir, open_process, replace_file
from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline import inference, mdx
from auto_amv.pipeline.probe import MediaProbeError

logger = logging.getLogger(__name__)
_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}
# One separation at a time keeps GPU and memory use bounded.
_inference_lock = threading.Lock()
GPU_MEMORY = 2560 * 1024 ** 2
GPU_MIN_MEMORY = 1536 * 1024 ** 2
# Windows drivers spill into system memory instead of failing, which is slower than the CPU.
GPU_SLOW_CHUNK_SEC = 20.0


def _models_root(config: Optional[dict] = None) -> Path:
    runtime = (config or {}).get("runtime") or {}
    bundled = bundled_models_dir()
    if bundled is not None:
        return bundled
    root = Path(os.environ.get("AUTO_AMV_ROOT") or "/app")
    return Path(runtime.get("models_dir") or root / "models")


def model_directories(config: Optional[dict] = None) -> list[Path]:
    """Persistent model locations, including the writable development cache mount."""
    base = _models_root(config)
    result = [base / "auto_lyrics", base / "cache" / "auto_lyrics"]
    if base == Path("/app/models"):
        result.append(Path("/home/appuser/.cache/auto_lyrics"))
    return result


def writable_model_directory(config: Optional[dict] = None) -> Path:
    for directory in model_directories(config):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
            return directory
        except OSError:
            continue
    raise RuntimeError("沒有可寫入的模型目錄")


def onnx_model_directories(config: Optional[dict] = None) -> list[Path]:
    return [_models_root(config), *model_directories(config)]


def resolve_onnx_model(spec: inference.ModelSpec, config: Optional[dict] = None,
                       check: Optional[Callable[[], None]] = None) -> Optional[Path]:
    return inference.ensure_model(spec, onnx_model_directories(config), lambda: writable_model_directory(config), check)


def audio_hash(audio_path: Path) -> str:
    digest = hashlib.sha256()
    with Path(audio_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def isolate_vocals(
    audio_path: Path,
    work_dir: Path,
    enabled: bool,
    timeout_sec: int = 900,
    enable_gpu: bool = True,
    *,
    cancel: Optional[Callable] = None,
    model: str = mdx.MODEL_NAME,
    config: Optional[dict] = None,
) -> Optional[Path]:
    if not enabled:
        return None
    audio_path = Path(audio_path)
    work_dir = Path(work_dir)

    def check() -> None:
        check_cancelled()
        if cancel:
            cancel()

    check()
    if not model or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in model):
        raise ValueError("invalid separation model")
    try:
        digest = audio_hash(audio_path)
    except OSError:
        logger.warning("vocal isolation unavailable: audio file cannot be read")
        return None

    output_dir = work_dir / "stems"
    cache_dir = output_dir / f"{model}-{digest}"
    cached = cache_dir / "vocals.wav"
    with _locks_guard:
        lock = _locks.setdefault(str(cache_dir.resolve()), threading.Lock())
    while not lock.acquire(timeout=0.25):
        check()
    try:
        check()
        if cached.is_file() and cached.stat().st_size > 0:
            return cached

        weights = _find_weights(config, check)
        if weights is None:
            logger.warning("vocal isolation model unavailable, fallback to mix")
            return None
        from auto_amv.core.machine import can_separate

        if not can_separate():
            logger.warning("not enough free memory for vocal isolation, fallback to mix")
            return None
        devices = ["cuda", "cpu"] if enable_gpu and _cuda_available() else ["cpu"]
        output_dir.mkdir(parents=True, exist_ok=True)
        for device in devices:
            check()
            with tempfile.TemporaryDirectory(prefix=".separate-", dir=output_dir) as temp:
                separated = Path(temp) / "vocals.wav"
                try:
                    _run_separation(audio_path, separated, weights, device, timeout_sec, check)
                    if not separated.is_file() or separated.stat().st_size == 0:
                        raise MediaProbeError("separation finished without a vocals track")
                    check()
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    replace_file(separated, cached)
                    (cache_dir / "cache.json").write_text(
                        json.dumps({"sha256": digest, "model": model, "device": device}),
                        encoding="utf-8",
                    )
                    return cached
                except (MediaProbeError, OSError) as exc:
                    check()
                    logger.warning("vocal isolation on %s failed (%s)", device, type(exc).__name__, extra={"report": True})
                    if isinstance(exc, _SeparationTimeout):
                        break
        logger.warning("vocal isolation unavailable, fallback to mix")
        return None
    finally:
        lock.release()


class _SeparationTimeout(MediaProbeError):
    pass


def _find_weights(config: Optional[dict], check: Callable[[], None]) -> Optional[Path]:
    if not inference.runtime_available():
        return None
    return resolve_onnx_model(mdx.MODEL, config, check)


def _decode(audio_path: Path, guard: Callable[[], None]) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(audio_path.resolve()),
               "-vn", "-ac", "2", "-ar", str(mdx.SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    with tempfile.TemporaryFile() as out:
        try:
            process = open_process(command, stdout=out, stderr=subprocess.DEVNULL, shell=False)
        except FileNotFoundError as exc:
            raise MediaProbeError("command not found: ffmpeg") from exc
        try:
            while True:
                guard()
                try:
                    code = process.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if code != 0:
            raise MediaProbeError(f"audio decoding failed with code {code}")
        out.seek(0)
        samples = np.frombuffer(out.read(), dtype="<f4")
    if samples.size < 2:
        raise MediaProbeError("audio is empty")
    return np.nan_to_num(samples[:samples.size // 2 * 2].reshape(-1, 2).T.copy())


def _run_separation(audio_path: Path, output: Path, weights: Path, device: str,
                    timeout_sec: float, check: Callable[[], None]) -> None:
    import soundfile

    while not _inference_lock.acquire(timeout=0.25):
        check()
    session = None
    pool = ThreadPoolExecutor(1)
    try:
        deadline = time.monotonic() + timeout_sec

        def guard() -> None:
            check()
            if time.monotonic() >= deadline:
                raise _SeparationTimeout("vocal separation timed out")

        guard()
        mix = _decode(audio_path, guard)
        try:
            session = inference.create_session(weights, device, gpu_memory=GPU_MEMORY,
                                               gpu_min_memory=GPU_MIN_MEMORY)
        except Exception as exc:
            raise MediaProbeError(f"cannot load separation model: {type(exc).__name__}") from exc
        name = session.get_inputs()[0].name
        runner = session

        def infer(spec: np.ndarray) -> np.ndarray:
            try:
                return runner.run(None, {name: spec})[0]
            except Exception as exc:
                raise MediaProbeError(f"separation failed: {type(exc).__name__}") from exc

        def predict(spec: np.ndarray) -> np.ndarray:
            if device != "cuda":
                return infer(spec)
            # A stalled GPU call cannot be interrupted, so wait for it from outside.
            future = pool.submit(infer, spec)
            limit = time.monotonic() + GPU_SLOW_CHUNK_SEC
            while True:
                guard()
                try:
                    return future.result(timeout=0.25)
                except FutureTimeout:
                    if future.done():
                        return future.result()
                    if time.monotonic() >= limit:
                        raise MediaProbeError("GPU separation is too slow") from None

        vocals = mdx.separate(mix, predict, guard)
        try:
            soundfile.write(str(output), vocals.T, mdx.SAMPLE_RATE, subtype="PCM_16", format="WAV")
        except (RuntimeError, ValueError) as exc:
            raise MediaProbeError("cannot write vocals track") from exc
    finally:
        pool.shutdown(wait=False)
        session = runner = None
        gc.collect()
        _inference_lock.release()


def _cuda_available() -> bool:
    return inference.cuda_available()
