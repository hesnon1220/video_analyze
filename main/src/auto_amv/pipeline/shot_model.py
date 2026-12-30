"""Shot boundaries from TransNetV2."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline import frame_reader, inference

logger = logging.getLogger(__name__)
SIZE = (48, 27)
WINDOW, STEP, EDGE = 100, 50, 25
GROUP = 8  # windows handed to the model at once
THRESHOLD = 0.5
# Transitions at least this long are treated as dissolves.
GRADUAL_SEC = 0.25
FLASH_SEC = 0.5


def _run(model, padded: np.ndarray, starts) -> np.ndarray:
    batch = np.stack([padded[s:s + WINDOW] for s in starts])
    return model.run(batch, check_cancelled)[:, EDGE:EDGE + STEP].reshape(-1, 2)


def _tail(count: int) -> int:
    return EDGE + STEP - (count % STEP or STEP)


def predict(model, frames: np.ndarray) -> np.ndarray:
    """Per-frame probabilities [N, 2] for a cut and for being inside a transition."""
    count = len(frames)
    padded = np.pad(frames, ((EDGE, _tail(count)), (0, 0), (0, 0), (0, 0)), mode="edge")
    starts = range(0, len(padded) - WINDOW + 1, STEP)
    out = [_run(model, padded, starts[at:at + GROUP]) for at in range(0, len(starts), GROUP)]
    return np.concatenate(out)[:count]


def predict_stream(model, frames: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Same result as predict(), computed while frames are still arriving. Returns (frames, probabilities)."""
    seen: list[np.ndarray] = []
    out: list[np.ndarray] = []
    done = 0  # windows already evaluated
    span = (GROUP - 1) * STEP + WINDOW

    def block(first: int, last: int) -> np.ndarray:
        """Padded frames [first, last), which must lie inside the decoded range."""
        part = np.stack(seen[max(0, first - EDGE):last - EDGE])
        return np.pad(part, ((max(0, EDGE - first), 0), (0, 0), (0, 0), (0, 0)), mode="edge")

    for frame in frames:
        seen.append(frame)
        if len(seen) + EDGE >= done * STEP + span:
            first = done * STEP
            out.append(_run(model, block(first, first + span), range(0, GROUP * STEP, STEP)))
            done += GROUP
    if not seen:
        raise frame_reader.DecodeError("no frames decoded")
    count = len(seen)
    first = done * STEP
    rest = np.stack(seen[max(0, first - EDGE):])
    rest = np.pad(rest, ((max(0, EDGE - first), _tail(count)), (0, 0), (0, 0), (0, 0)), mode="edge")
    starts = range(0, len(rest) - WINDOW + 1, STEP)
    out += [_run(model, rest, starts[at:at + GROUP]) for at in range(0, len(starts), GROUP)]
    return np.stack(seen), np.concatenate(out)[:count]


def _runs(mask: np.ndarray, join: int = 0) -> list[list[int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    runs: list[list[int]] = []
    for a, b in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if runs and a - runs[-1][1] <= join:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return runs


def _small(frames: np.ndarray) -> np.ndarray:
    """16x9 float thumbnails for comparing frames around a cut."""
    return frames.reshape(len(frames), 9, 3, 16, 3, 3).mean(axis=(2, 4), dtype=np.float32) / 255.0


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def find_transitions(probs: np.ndarray, frames: np.ndarray, fps: float, start: float = 0.0,
                     threshold: float = THRESHOLD, gradual: bool = True) -> list[dict[str, Any]]:
    """Transitions in the format used by scene_detector. A positive frame is the last of its shot."""
    single, many = probs[:, 0], probs[:, 1]
    count = len(probs)
    small = _small(frames)
    longest = int(round(GRADUAL_SEC * fps))
    found: list[dict[str, Any]] = []  # in frames: cut = first frame of the next shot

    spans = [r for r in _runs(many > threshold, join=2) if r[1] - r[0] >= max(4, longest)] if gradual else []
    for a, b in spans:
        if b - a > 4 * fps:
            continue
        found.append({"cut": (a + b + 1) // 2, "begin": a, "end": min(count - 1, b), "gradual": True,
                      "score": float(many[a:b].max())})
    for a, b in _runs(single > threshold, join=1):
        peak = a + int(single[a:b].argmax())
        if any(f["begin"] - 2 <= peak <= f["end"] + 2 for f in found if f["gradual"]):
            continue
        if gradual and b - a >= max(4, longest):
            found.append({"cut": (a + b + 1) // 2, "begin": a, "end": min(count - 1, b), "gradual": True,
                          "score": float(single[peak])})
        else:
            found.append({"cut": b, "begin": max(0, b - 1), "end": b, "gradual": False,
                          "score": float(single[peak])})
    found = sorted((f for f in found if 0 < f["cut"] < count), key=lambda f: f["cut"])

    kept: list[dict[str, Any]] = []
    flash = max(2, int(round(FLASH_SEC * fps)))
    i = 0
    while i < len(found):
        item = found[i]
        if not item["gradual"]:
            before = small[max(0, item["cut"] - 2)]
            jump = _gap(before, small[min(count - 1, item["cut"] + 1)])
            # The picture returns to the same shot within half a second: a flash or impact frame.
            j = i + 1
            while j < len(found) and not found[j]["gradual"] and found[j]["cut"] - item["cut"] <= flash:
                after = small[min(count - 1, found[j]["cut"] + 1)]
                if jump > 0.02 and _gap(before, after) <= max(0.03, jump * 0.3):
                    break
                j += 1
            else:
                j = -1
            if j > 0:
                i = j + 1
                continue
            if kept and not kept[-1]["gradual"] and item["cut"] - kept[-1]["cut"] <= 3:
                if item["score"] > kept[-1]["score"]:
                    kept[-1] = item
                i += 1
                continue
        kept.append(item)
        i += 1

    def at(index: int) -> float:
        return start + index / fps

    return [{"time": at(f["cut"]), "begin": at(f["begin"]), "end": at(f["end"]), "gradual": f["gradual"]}
            for f in kept]


def decode(video_path: Path, start: float, end: float, hardware: Optional[bool] = None):
    stream = frame_reader.open_stream(video_path)
    return stream, frame_reader.read_all(stream, SIZE, start, end, "rgb24", hardware)


def _background_threads() -> int:
    """Leave CPU time for the work running alongside."""
    from auto_amv.core.machine import active_guard, read_cpus

    guard = active_guard()
    return max(1, min(4, (guard.limits.tool_threads if guard is not None else read_cpus()) // 2))


class Ahead:
    """Thumbnails decoded on a background thread that can be read while they arrive."""

    def __init__(self, path: Path, start: float, end: float, hardware: Optional[bool] = None):
        self.path, self.window, self.hardware = path, (start, end), hardware
        self.stream = None
        self.range: Optional[tuple[float, float]] = None
        self.error: Optional[BaseException] = None
        self._frames: list = []
        self._ready = threading.Condition()
        self._opened = self._done = self._stopped = False

    def fill(self) -> None:
        from auto_amv.pipeline.scene_detector import analysis_window

        reader = None
        try:
            begin, finish, _ = analysis_window(self.path, *self.window)
            self.range = (begin, finish)
            self.stream = frame_reader.open_stream(self.path)
            with self._ready:
                self._opened = True
                self._ready.notify_all()
            reader = frame_reader.read_frames(self.stream, SIZE, begin, finish, "rgb24", hardware=self.hardware,
                                              threads=_background_threads())
            for _, frame in reader:
                if self._stopped:
                    break
                self._frames.append(frame)
                if len(self._frames) % 24 == 0:
                    with self._ready:
                        self._ready.notify_all()
        except BaseException as exc:  # handed to the reader
            self.error = exc
        finally:
            if reader is not None:
                reader.close()
            with self._ready:
                self._opened = self._done = True
                self._ready.notify_all()

    def stop(self) -> None:
        self._stopped = True

    @property
    def busy(self) -> bool:
        return not self._done

    def _wait(self, ready) -> None:
        while True:
            with self._ready:
                if ready():
                    return
                self._ready.wait(0.5)
            check_cancelled()

    def matches(self, start: float, end: float) -> bool:
        self._wait(lambda: self._opened)
        return self.stream is not None and self.range == (start, end)

    def frames(self) -> Iterator[np.ndarray]:
        at = 0
        while True:
            self._wait(lambda: self._done or len(self._frames) >= at + 24)
            finished, limit = self._done, len(self._frames)
            while at < limit:
                yield self._frames[at]
                self._frames[at] = None
                at += 1
            if finished:
                if self.error is not None:
                    raise self.error
                return


def detect(model, video_path: Path, config: dict[str, Any], start: float, end: float,
           decoded=None) -> Optional[list[dict[str, Any]]]:
    """Transitions between start and end, or None when the caller should fall back."""
    settings = config.get("scene_detection") or {}
    try:
        if isinstance(decoded, Ahead):
            if decoded.matches(start, end):
                stream = decoded.stream
                frames, probs = predict_stream(model, decoded.frames())
            else:
                decoded.stop()
                decoded = None
        elif decoded:
            stream, frames = decoded
            probs = predict(model, frames)
        if not decoded:
            stream = frame_reader.open_stream(video_path)
            reader = frame_reader.read_frames(stream, SIZE, start, end, "rgb24",
                                              hardware=settings.get("hardware_decode"))
            try:
                frames, probs = predict_stream(model, (frame for _, frame in reader))
            finally:
                reader.close()
        return find_transitions(probs, frames, stream.fps, start,
                                float(settings.get("transnet_threshold", THRESHOLD)),
                                bool(settings.get("detect_gradual", True)))
    except Exception as exc:
        logger.warning("shot model failed (%s: %s)", type(exc).__name__, exc, extra={"report": True})
        inference.note("場景偵測模型執行失敗，已改用基本場景偵測")
        return None
