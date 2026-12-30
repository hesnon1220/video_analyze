"""Progress of one render, shared by the steps that compose a film."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Optional

from auto_amv.pipeline import probe

# Receives the finished share of the render (0 to 1) and what is being done.
RenderProgressFn = Callable[[float, str], None]
PROGRESS_FILE = "render_progress.txt"
_FRAME = re.compile(rb"^frame=\s*(\d+)\s*$", re.MULTILINE)


class _Tracker:
    def __init__(self, report: RenderProgressFn):
        self.report = report
        self.weights: dict[str, float] = {}
        self.total = 1.0
        self.done = 0.0
        self.weight = 0.0
        self.label = ""
        self.shown = -1.0
        self.folder: Optional[Path] = None

    def plan(self, folder: Path, weights: dict[str, float]) -> None:
        self.folder = folder
        self.weights = {name: w for name, w in weights.items() if w > 0}
        self.total = sum(self.weights.values()) or 1.0

    def begin(self, name: str, label: str) -> None:
        self.done += self.weight
        self.weight = self.weights.get(name, 0.0)
        self.label = label
        self.advance(0.0)

    def advance(self, share: float, detail: str = "") -> None:
        share = min(1.0, max(0.0, share))
        value = max(self.shown, min(1.0, (self.done + self.weight * share) / self.total))
        self.shown = value
        self.report(value, f"{self.label}{detail}")


_tracker: ContextVar[Optional[_Tracker]] = ContextVar("render_progress", default=None)


@contextmanager
def tracking(report: Optional[RenderProgressFn]):
    token = _tracker.set(_Tracker(report) if report else None)
    try:
        yield
    finally:
        _tracker.reset(token)


def plan(folder: Path, weights: dict[str, float]) -> None:
    """Relative cost of each stage, in the order they run."""
    tracker = _tracker.get()
    if tracker:
        tracker.plan(folder, weights)


def begin(name: str, label: str) -> None:
    tracker = _tracker.get()
    if tracker:
        tracker.begin(name, label)


def step(index: int, count: int) -> None:
    tracker = _tracker.get()
    if tracker and count:
        tracker.advance(index / count, f" {index + 1}/{count}")


def encoded_frames(path: Path) -> int:
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 1024))
            tail = handle.read()
    except OSError:
        return 0
    found = _FRAME.findall(tail)
    return int(found[-1]) if found else 0


def encode(args: list[str], timeout: int, frames: int, cwd: Optional[str] = None, run=None):
    """Run a long FFmpeg encode and report how many of its frames are done."""
    run = run or probe.run_command
    tracker = _tracker.get()
    extra = {"cwd": cwd} if cwd else {}
    if tracker is None or tracker.folder is None or frames <= 0:
        return run(args, timeout=timeout, **extra)
    path = (tracker.folder / PROGRESS_FILE).resolve()
    path.unlink(missing_ok=True)

    def poll() -> None:
        share = min(1.0, encoded_frames(path) / frames)
        if share >= 0.01:
            # The page appends the job's overall percentage, so this one is worded apart.
            tracker.advance(share, f"（此步驟 {int(share * 100)}%）")

    try:
        return run([args[0], "-progress", f"file:{path}", *args[1:]], timeout=timeout, poll=poll, **extra)
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
