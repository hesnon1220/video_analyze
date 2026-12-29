from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.probe import MediaProbeError, run_command

logger = logging.getLogger(__name__)
_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def model_directories(config: Optional[dict] = None) -> list[Path]:
    """Persistent model locations, including the writable development cache mount."""
    runtime = (config or {}).get("runtime") or {}
    root = Path(os.environ.get("AUTO_AMV_ROOT") or "/app")
    base = Path(runtime.get("models_dir") or root / "models")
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
    model: str = "htdemucs",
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

        legacy = _legacy_cache(output_dir, audio_path, digest, model)
        devices = ["cuda", "cpu"] if enable_gpu and _cuda_available() else ["cpu"]
        output_dir.mkdir(parents=True, exist_ok=True)
        if legacy is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            temporary = cache_dir / ".vocals.tmp"
            try:
                shutil.copyfile(legacy, temporary)
                os.replace(temporary, cached)
            finally:
                temporary.unlink(missing_ok=True)
            return cached

        env = _demucs_env(config)
        for device in devices:
            check()
            with tempfile.TemporaryDirectory(prefix=".separate-", dir=output_dir) as temp:
                temp_dir = Path(temp)
                # A neutral filename also prevents Demucs from interpreting a leading dash as an option.
                source = temp_dir / ("input" + (audio_path.suffix.lower() or ".wav"))
                try:
                    os.symlink(audio_path.resolve(), source)
                except OSError:
                    shutil.copyfile(audio_path, source)
                separated = temp_dir / "output"
                command = [
                    sys.executable,
                    "-m",
                    "demucs",
                    "--two-stems",
                    "vocals",
                    "-n",
                    model,
                    "-d",
                    device,
                    "-o",
                    str(separated),
                    str(source),
                ]
                try:
                    _run_separation(command, timeout_sec, check, env, cancellable=cancel is not None)
                    matches = sorted(separated.rglob("vocals.wav"))
                    matches = [p for p in matches if p.is_file() and p.stat().st_size > 0]
                    if not matches:
                        raise MediaProbeError("Demucs finished without a vocals track")
                    check()
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    os.replace(matches[0], cached)
                    (cache_dir / "cache.json").write_text(
                        json.dumps({"sha256": digest, "model": model, "device": device}),
                        encoding="utf-8",
                    )
                    return cached
                except (MediaProbeError, OSError) as exc:
                    check()
                    logger.warning("vocal isolation on %s failed (%s)", device, type(exc).__name__)
        logger.warning("vocal isolation unavailable, fallback to mix")
        return None
    finally:
        lock.release()


def _legacy_cache(output_dir: Path, audio_path: Path, digest: str, model: str) -> Optional[Path]:
    """Reuse a legacy stem only when the job record identifies the same audio."""
    if model != "htdemucs" or not output_dir.is_dir():
        return None
    legacy = output_dir / model / audio_path.stem / "vocals.wav"
    if not legacy.is_file() or legacy.stat().st_size == 0:
        return None
    try:
        job = json.loads((output_dir.parent.parent / "job.json").read_text(encoding="utf-8"))
        name = (job.get("inputs") or {}).get("audio")
        if not isinstance(name, str) or Path(name).name != name:
            return None
        original = output_dir.parent.parent / "input" / name
        if original.resolve() != audio_path.resolve():
            return None
        if audio_hash(original) == digest and legacy.stat().st_mtime >= original.stat().st_mtime:
            return legacy
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _demucs_env(config: Optional[dict]) -> dict[str, str]:
    env = dict(os.environ)
    current = env.get("TORCH_HOME")
    if current:
        path = Path(current)
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if os.access(probe, os.W_OK):
            return env
    try:
        env["TORCH_HOME"] = str(writable_model_directory(config) / "torch")
    except RuntimeError:
        pass
    return env


def _run_separation(
    command: list[str],
    timeout_sec: int,
    check: Callable,
    env: dict[str, str],
    cancellable: bool,
) -> None:
    check()
    if not cancellable and env.get("TORCH_HOME") == os.environ.get("TORCH_HOME"):
        run_command(command, timeout=timeout_sec)
        return
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
            env=env,
        )
    except FileNotFoundError as exc:
        raise MediaProbeError("Demucs command not found") from exc
    deadline = time.monotonic() + timeout_sec
    try:
        while True:
            check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MediaProbeError("vocal separation timed out")
            try:
                code = process.wait(timeout=min(0.25, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if code != 0:
            raise MediaProbeError(f"Demucs failed with code {code}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
