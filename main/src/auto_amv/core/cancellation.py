from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

_cancel_file: ContextVar[Optional[Path]] = ContextVar("auto_amv_cancel_file", default=None)


class JobCancelled(BaseException):
    """Cooperative cancellation; bypasses pipeline fallback handlers."""


def check_cancelled() -> None:
    path = _cancel_file.get()
    if path is not None and path.exists():
        raise JobCancelled("工作已取消")


@contextmanager
def cancellation_scope(path: Optional[Path]):
    token = _cancel_file.set(path)
    try:
        yield
    finally:
        _cancel_file.reset(token)
