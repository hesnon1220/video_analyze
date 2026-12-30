from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional


class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t)
        for name in ("peak", "working_set", "qpp", "qp", "qpnp", "qnp", "pagefile", "peak_pagefile")
    ]


def _windows_rss_mb() -> float:
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_ulong]
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return 0.0
    return round(counters.working_set / (1024.0 * 1024.0), 1)


def current_rss_mb() -> float:
    if os.name == "nt":
        return _windows_rss_mb()
    status = Path("/proc/self/status")
    if status.exists():
        try:
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
        except (OSError, ValueError, IndexError):
            return 0.0
    return 0.0


class StageMeter:
    def __init__(self, path: Path):
        self.path = path
        self.stages: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def measure(self, name: str) -> "_Stage":
        return _Stage(self, name)

    def record(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.stages.append(payload)
            self.path.write_text(
                json.dumps({"stages": self.stages}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


class _Stage:
    def __init__(self, meter: StageMeter, name: str):
        self.meter = meter
        self.name = name
        self.started = 0.0
        self.peak_rss_mb = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "_Stage":
        self.started = time.perf_counter()
        self.peak_rss_mb = current_rss_mb()
        self._thread = threading.Thread(target=self._sample, name="amv-stage-meter", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        elapsed = round(time.perf_counter() - self.started, 3)
        self.meter.record(
            {
                "name": self.name,
                "elapsed_sec": elapsed,
                "peak_rss_mb": round(max(self.peak_rss_mb, current_rss_mb()), 1),
                "ok": exc_type is None,
            }
        )

    def _sample(self) -> None:
        while not self._stop.wait(0.4):
            self.peak_rss_mb = max(self.peak_rss_mb, current_rss_mb())
