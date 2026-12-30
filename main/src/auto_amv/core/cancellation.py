from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

_cancel_file: ContextVar[Optional[Path]] = ContextVar("auto_amv_cancel_file", default=None)
_guarded: ContextVar[bool] = ContextVar("auto_amv_guarded", default=False)
# Worker threads inside a job do not inherit context variables.
_guarded_jobs = 0


class JobCancelled(BaseException):
    """Cooperative cancellation; bypasses pipeline fallback handlers."""


def check_cancelled() -> None:
    if _guarded_jobs and (_guarded.get() or threading.current_thread().name.startswith("amv-scene")):
        from auto_amv.core.machine import ResourceInterrupt, stop_reason

        reason = stop_reason()
        if reason:
            raise ResourceInterrupt(reason)
    path = _cancel_file.get()
    if path is not None and path.exists():
        raise JobCancelled("工作已取消")


def interruptible() -> bool:
    return _cancel_file.get() is not None or _guarded.get()


@contextmanager
def guard_scope():
    global _guarded_jobs
    token = _guarded.set(True)
    _guarded_jobs += 1
    try:
        yield
    finally:
        _guarded_jobs -= 1
        _guarded.reset(token)


@contextmanager
def cancellation_scope(path: Optional[Path]):
    token = _cancel_file.set(path)
    try:
        yield
    finally:
        _cancel_file.reset(token)
