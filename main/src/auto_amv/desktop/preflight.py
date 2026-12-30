"""Check the machine and the bundled components before any job can start."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

from auto_amv.core import machine
from auto_amv.core.portable import replace_file, run_process

ENCODERS = ("libx264", "libx265", "libvpx-vp9", "aac", "libopus")
FILTERS = ("ass", "drawtext", "xfade", "tpad", "boxblur")
FONTS = ("NotoSansCJK-Regular.ttc", "NotoSerifCJK-Regular.ttc")
GPU_TEST_SECONDS = 90

_report: dict[str, Any] = {}


def report() -> dict[str, Any]:
    guard = machine.active_guard()
    return {**_report, **(guard.report() if guard else {})}


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    replace_file(temp, path)


def check_tools(fonts: Path) -> list[str]:
    problems = []
    try:
        for flag, wanted in (("-encoders", ENCODERS), ("-filters", FILTERS)):
            out = run_process(["ffmpeg", "-hide_banner", flag], capture_output=True, text=True, timeout=30).stdout
            names = {parts[1] for parts in map(str.split, out.splitlines()) if len(parts) > 2}
            problems += [f"FFmpeg 缺少 {name}" for name in wanted if name not in names]
        run_process(["ffprobe", "-version"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        problems.append("無法執行隨附的 FFmpeg")
    return problems + [f"缺少字型 {name}" for name in FONTS if not (fonts / name).is_file()]


def check_models(models: Path) -> list[str]:
    from auto_amv.pipeline import inference

    problems = []
    for spec in (inference.DETECTOR_MODEL, inference.SEPARATOR_MODEL):
        path = models / spec.filename
        if not path.is_file():
            problems.append(f"缺少模型 {spec.filename}")
        elif inference._sha256(path) != spec.sha256:
            problems.append(f"模型 {spec.filename} 已損毀")
            # Move it aside so the normal download path can replace it.
            try:
                replace_file(path, path.with_suffix(".broken"))
            except OSError:
                pass
    for name, entry in inference.load_catalog().items():
        for spec in inference.bundle(name).files:
            path = models / spec.filename
            # Optional models are fetched again on demand; only damaged ones are worth reporting.
            if path.is_file() and not inference.verified(spec, path):
                problems.append(f"模型 {spec.filename} 已損毀")
                try:
                    replace_file(path, path.with_name(path.name + ".broken"))
                except OSError:
                    pass
    return problems


def gpu_selftest(models: Path) -> None:
    """Run real work on both inference engines. Executed in a separate process."""
    import numpy as np

    from auto_amv.pipeline import auto_lyrics_audio as speech, inference

    if inference.torch_available():
        inference.preload_cuda()
        from auto_amv.pipeline import torch_runtime

        torch_runtime.selftest()

    session = inference.create_session(models / inference.DETECTOR_MODEL.filename, "cuda", threads=1)
    spec = session.get_inputs()[0]
    output = session.run(None, {spec.name: np.full((1, 3, spec.shape[2], spec.shape[3]), 114, np.float32)})[0]
    if not np.isfinite(output).all():
        raise RuntimeError("invalid GPU output")
    if inference.cuda_major() >= 13:
        return
    _, path = speech.resolve_model({}, {})
    if path is not None:
        speech._ensure_whisper_importable()
        from faster_whisper import WhisperModel

        model = WhisperModel(str(path), device="cuda", compute_type="float16", local_files_only=True)
        segments, _ = model.transcribe(np.zeros(16000, np.float32), language="en", beam_size=1)
        list(segments)


def _run_gpu_test(layout) -> bool:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
            "from auto_amv.desktop.preflight import gpu_selftest; gpu_selftest(Path(sys.argv[2]))")
    source = str(Path(__file__).resolve().parents[2])
    try:
        done = run_process([sys.executable, "-I", "-B", "-X", "utf8", "-c", code, source, str(layout.models)],
                           capture_output=True, text=True, timeout=GPU_TEST_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return False
    if done.returncode:
        print("GPU 自我檢查失敗，改用 CPU：" + done.stderr.strip()[-300:], file=sys.stderr)
    return done.returncode == 0


def _stamp(path: Path) -> list:
    try:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]
    except OSError:
        return []


def prepare(layout, cpu_threads: int = 0, min_free_gb: Optional[float] = None,
            detected: Optional[dict] = None) -> machine.Guard:
    """Install limits for this machine. `detected` is the native launcher's report."""
    from auto_amv.pipeline import inference

    hardware = (detected or {}).get("hardware") or {}
    assessment = (detected or {}).get("assessment") or {}
    gpu = next((g for g in hardware.get("gpus") or [] if g.get("vendor") == "nvidia"), {})
    allowed = bool(inference._nvidia_dirs()) and bool(assessment.get("gpu_usable", True))

    cache_path = layout.home / "state" / "selfcheck.json"
    cache = _load(cache_path)
    key = [layout.runtime.name, layout.tools.name, layout.app.name,
           _stamp(layout.models / inference.DETECTOR_MODEL.filename),
           _stamp(layout.models / inference.SEPARATOR_MODEL.filename)]
    if cache.get("key") != key or cache.get("problems"):
        fatal = check_tools(layout.fonts_dir)
        if fatal:
            raise RuntimeError("程式元件不完整，請重新下載：" + "、".join(fatal))
        cache = {"key": key, "problems": check_models(layout.models), "gpu": cache.get("gpu")}
    problems = list(cache["problems"])

    if allowed:
        gpu_key = [layout.runtime.name, gpu.get("name", ""), gpu.get("driver", "")]
        tested = cache.get("gpu") or {}
        expired = not tested.get("ok") and time.time() - float(tested.get("at") or 0) > 86400
        if tested.get("key") != gpu_key or expired:
            # Recorded first, so a crash of the whole machine is not repeated on the next start.
            cache["gpu"] = {"key": gpu_key, "ok": False, "at": time.time()}
            _save(cache_path, cache)
            cache["gpu"]["ok"] = _run_gpu_test(layout)
        allowed = bool(cache["gpu"].get("ok"))
        if not allowed:
            problems.append("GPU 自我檢查未通過，改用 CPU")
    _save(cache_path, cache)
    if not allowed:
        inference.disable_cuda()

    guard = machine.Guard(layout.userdata, disk_kind=(hardware.get("data_disk") or {}).get("kind", "unknown"),
                          gpu_allowed=allowed, gpu_total=int(gpu.get("memory_total") or 0),
                          max_workers=cpu_threads, fixed_disk=min_free_gb)
    machine.install_guard(guard)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(guard.limits.max_workers)
    from auto_amv.core.resources import apply_thread_limits

    apply_thread_limits(guard.limits.workers)
    _report.clear()
    _report.update({"detected": detected or {}, "problems": problems})
    return guard
