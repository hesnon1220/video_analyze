from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any


SCENE_WORKER_CAP = 4


def logical_cpus() -> int:
    return max(1, int(os.cpu_count() or 1))


def cpu_percent(sample_sec: float = 0.12) -> float:
    first = _read_cpu_times()
    if first is None:
        return 0.0
    time.sleep(max(0.05, sample_sec))
    second = _read_cpu_times()
    if second is None:
        return 0.0
    idle_delta = second[0] - first[0]
    total_delta = second[1] - first[1]
    if total_delta <= 0:
        return 0.0
    busy = 1.0 - (idle_delta / total_delta)
    return round(min(100.0, max(0.0, busy * 100.0)), 1)


def plan_resources(
    cpu_threads: int = 0,
    enable_gpu: bool = True,
    gpu_available: bool = False,
    sample: bool = True,
) -> dict[str, Any]:
    from auto_amv.core.machine import active_guard

    guard = active_guard()
    if guard is not None:
        return _guarded_plan(guard, int(cpu_threads or 0), enable_gpu, gpu_available, sample)
    logical = logical_cpus()
    requested = int(cpu_threads or 0)
    quota = logical if requested <= 0 else min(max(1, requested), logical)
    load = cpu_percent() if sample else 0.0
    busy_cores = int(round(logical * load / 100.0))
    spare = max(1, logical - busy_cores - 1)
    if load >= 80:
        workers = 1
    elif load >= 55:
        workers = max(1, min(quota, spare, max(1, quota // 2)))
    else:
        workers = max(1, min(quota, spare if spare < quota else quota))
    if requested <= 0:
        workers = min(workers, SCENE_WORKER_CAP, quota)
    gpu_enabled = bool(enable_gpu and gpu_available)
    return {
        "logical_cpus": logical,
        "cpu_threads": requested,
        "quota": quota,
        "cpu_percent": load,
        "worker_threads": workers,
        "worker_cap": SCENE_WORKER_CAP if requested <= 0 else quota,
        "enable_gpu": bool(enable_gpu),
        "gpu_available": bool(gpu_available),
        "gpu_enabled": gpu_enabled,
    }


def _guarded_plan(guard, requested: int, enable_gpu: bool, gpu_available: bool, sample: bool) -> dict[str, Any]:
    limits = guard.refresh()
    logical = guard.cpus
    workers = guard.workers(requested)
    load = cpu_percent() if sample else 0.0
    spare = max(1, logical - int(round(logical * load / 100.0)) - 1)
    workers = 1 if load >= 80 else min(workers, spare)
    return {
        "logical_cpus": logical,
        "cpu_threads": guard.workers(requested) if requested > 0 else 0,
        "quota": limits.max_workers,
        "cpu_percent": load,
        "worker_threads": workers,
        "worker_cap": limits.max_workers if requested > 0 else limits.workers,
        "enable_gpu": bool(enable_gpu),
        "gpu_available": bool(gpu_available),
        "gpu_enabled": bool(enable_gpu and gpu_available),
    }


def apply_thread_limits(worker_threads: int) -> None:
    threads = max(1, int(worker_threads or 1))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads)
    try:
        import cv2

        cv2.setNumThreads(1 if threads > 1 else threads)
    except Exception:
        pass
    from auto_amv.pipeline import inference

    inference.set_threads(threads)


def scene_workers(config: dict[str, Any] | None) -> int:
    runtime = (config or {}).get("runtime") or {}
    try:
        workers = int(runtime.get("worker_threads") or 1)
    except (TypeError, ValueError):
        workers = 1
    return max(1, workers)


def _read_windows_cpu_times() -> tuple[int, int] | None:
    import ctypes

    idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    # Kernel time already includes idle time.
    return idle.value, kernel.value + user.value


def _read_cpu_times() -> tuple[int, int] | None:
    if os.name == "nt":
        return _read_windows_cpu_times()
    stat = Path("/proc/stat")
    if not stat.exists():
        return None
    try:
        line = stat.read_text(encoding="utf-8").splitlines()[0]
    except OSError:
        return None
    parts = line.split()
    if len(parts) < 5 or parts[0] != "cpu":
        return None
    values = [int(item) for item in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values)
