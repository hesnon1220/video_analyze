"""Sequential decoding through an FFmpeg process.

FFmpeg places frames on a constant grid using their real timestamps, so frame `i` is always
at `start + i / fps`, even for variable frame rates or a wrong average rate in the container.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.machine import active_guard, read_cpus
from auto_amv.core.portable import open_process
from auto_amv.pipeline.probe import MediaProbeError, run_command

logger = logging.getLogger(__name__)
MAX_FPS = 60
STALL_SECONDS = 120


class DecodeError(ValueError):
    pass


@dataclass(frozen=True)
class Stream:
    path: Path
    width: int
    height: int
    rate: Fraction
    duration: float

    @property
    def fps(self) -> float:
        return float(self.rate)


def _rate(text) -> Optional[Fraction]:
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return value if 1 <= value <= 1000 else None


def choose_rate(average, nominal) -> Fraction:
    """Grid rate. The nominal rate is preferred because averages in MKV files are often off."""
    avg, real = _rate(average), _rate(nominal)
    rate = avg or real or Fraction(24)
    if avg and real and real <= 120 and abs(real - avg) / avg < 0.1:
        rate = real
    while rate > MAX_FPS:
        rate /= 2
    return rate.limit_denominator(1001)


def open_stream(path: Path) -> Stream:
    try:
        done = run_command(["ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json",
                            "-show_format", "-show_streams", str(path)], timeout=30)
        payload = json.loads(done.stdout or "{}")
    except (MediaProbeError, ValueError) as exc:
        raise DecodeError(f"unable to open video: {Path(path).name}") from exc
    streams = payload.get("streams") or []
    if not streams:
        raise DecodeError(f"unable to open video: {Path(path).name}")
    info = streams[0]
    width, height = int(info.get("width") or 0), int(info.get("height") or 0)
    if width <= 0 or height <= 0:
        raise DecodeError(f"unable to open video: {Path(path).name}")
    rotation = (info.get("tags") or {}).get("rotate", 0)
    for side in info.get("side_data_list") or []:
        rotation = side.get("rotation", rotation)
    try:
        if abs(int(float(rotation))) % 180 == 90:
            width, height = height, width
    except (TypeError, ValueError):
        pass
    duration = float((payload.get("format") or {}).get("duration") or info.get("duration") or 0.0)
    return Stream(Path(path), width, height, choose_rate(info.get("avg_frame_rate"), info.get("r_frame_rate")),
                  duration)


def fit_size(stream: Stream, longest: int) -> tuple[int, int]:
    """Size with the same aspect ratio whose longer side is at most `longest`."""
    scale = min(1.0, longest / max(stream.width, stream.height))
    return max(2, int(round(stream.width * scale))), max(2, int(round(stream.height * scale)))


def _balanced(terms: list[str]) -> str:
    # FFmpeg limits how deeply an expression may nest.
    if len(terms) == 1:
        return terms[0]
    middle = len(terms) // 2
    return f"({_balanced(terms[:middle])}+{_balanced(terms[middle:])})"


def select_expression(indexes: list[int]) -> str:
    runs: list[list[int]] = []
    for index in indexes:
        if runs and index == runs[-1][1] + 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return _balanced([f"eq(n,{a})" if a == b else f"between(n,{a},{b})" for a, b in runs])


def _command(stream: Stream, start: float, end: Optional[float], size: tuple[int, int], pixel: str,
             select: str, hardware: bool, threads: int) -> list[str]:
    command = ["ffmpeg", "-v", "error", "-nostdin"]
    if not threads and active_guard() is None:
        # Left alone, FFmpeg ignores container CPU limits and crowds out concurrent work.
        threads = max(1, min(8, read_cpus()))
    if threads:
        command += ["-filter_threads", str(min(threads, 2)), "-threads", str(threads)]
    if hardware:
        command += ["-hwaccel", "cuda"]
    if start > 0:
        command += ["-ss", f"{start:.6f}"]
    if end is not None:
        command += ["-t", f"{max(end - start, 0.001):.6f}"]
    command += ["-i", str(stream.path), "-map", "0:v:0", "-an", "-sn", "-dn"]
    chain = f"fps={stream.rate.numerator}/{stream.rate.denominator}:start_time=0"
    tail = f"scale={size[0]}:{size[1]}:flags=bilinear,format={pixel}"
    if select:
        command += ["-vf", f"{chain},select='{select}',{tail}", "-fps_mode", "passthrough"]
    else:
        command += ["-vf", f"{chain},{tail}"]
    return command + ["-f", "rawvideo", "-pix_fmt", pixel, "pipe:1"]


@contextmanager
def _decoder(command: list[str], frame_bytes: int, depth: int = 8):
    """Yield a function returning the next frame's bytes, decoded ahead on another thread."""
    try:
        process = open_process(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    except FileNotFoundError as exc:
        raise DecodeError("command not found: ffmpeg") from exc
    frames: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                frames.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def pump() -> None:
        try:
            while not stop.is_set():
                buffer = bytearray(frame_bytes)
                view, filled = memoryview(buffer), 0
                while filled < frame_bytes:
                    got = process.stdout.readinto(view[filled:])
                    if not got:
                        break
                    filled += got
                if filled < frame_bytes or not put(buffer):
                    break
        except (OSError, ValueError):
            pass
        put(None)

    worker = threading.Thread(target=pump, name="amv-decode", daemon=True)
    worker.start()

    def next_frame():
        waited = 0.0
        while True:
            try:
                return frames.get(timeout=0.5)
            except queue.Empty:
                check_cancelled()
                waited += 0.5
                if waited > STALL_SECONDS:
                    raise DecodeError("video decoding stalled") from None

    try:
        yield next_frame, process
    finally:
        stop.set()
        if process.poll() is None:
            process.kill()
        process.wait()
        worker.join(timeout=2)
        process.stdout.close()


def _hardware(enabled: Optional[bool]) -> bool:
    if enabled is None:
        return os.environ.get("AUTO_AMV_HW_DECODE", "").strip().lower() in {"1", "true", "on", "cuda"}
    return enabled


def read_frames(stream: Stream, size: tuple[int, int], start: float = 0.0, end: Optional[float] = None,
                pixel: str = "bgr24", indexes: Optional[Iterable[int]] = None, hardware: Optional[bool] = None,
                threads: int = 0) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, frame). Only the listed indexes are converted and transferred when given."""
    start = max(0.0, float(start))
    wanted = sorted({int(i) for i in indexes if i >= 0}) if indexes is not None else None
    if wanted is not None and not wanted:
        return
    use_hw = _hardware(hardware)
    produced = 0
    try:
        for item in _read(stream, size, start, end, pixel, wanted, use_hw, threads):
            produced += 1
            yield item
    except DecodeError:
        if not use_hw or produced:
            raise
        logger.warning("hardware decoding failed, using the CPU")
        yield from _read(stream, size, start, end, pixel, wanted, False, threads)


# Keeps each command line well below the Windows limit of 32767 characters.
SELECT_CHUNK = 1200
AHEAD_BYTES = 16 * 1024 ** 2


def _read(stream, size, start, end, pixel, wanted, hardware, threads):
    width, height = size
    frame_bytes = width * height * 3
    if wanted is None:
        groups = [(0, None)]
    else:
        groups = [(wanted[i], wanted[i:i + SELECT_CHUNK]) for i in range(0, len(wanted), SELECT_CHUNK)]
    for offset, group in groups:
        begin = start + offset / stream.fps
        stop_at, select = end, ""
        if group is not None:
            limit = start + (group[-1] + 2) / stream.fps
            stop_at = limit if end is None else min(end, limit)
            select = select_expression([i - offset for i in group])
        command = _command(stream, begin, stop_at, size, pixel, select, hardware, threads)
        count = 0
        # Thumbnails are cheap, so decoding may run well ahead while the model works.
        depth = max(8, min(1200, AHEAD_BYTES // max(1, frame_bytes)))
        with _decoder(command, frame_bytes, depth) as (next_frame, process):
            while group is None or count < len(group):
                data = next_frame()
                if data is None:
                    code = process.wait()
                    if code != 0 and (count == 0 or hardware):
                        raise DecodeError(f"unable to decode video: {stream.path.name}")
                    break
                if count % 24 == 0:
                    check_cancelled()
                frame = np.frombuffer(data, np.uint8).reshape(height, width, 3)
                yield (group[count] if group is not None else count), frame
                count += 1


def frame_index(stream: Stream, start: float, stamp: float) -> int:
    return max(0, int(math.floor((stamp - start) * stream.fps + 0.5)))


def read_all(stream: Stream, size: tuple[int, int], start: float = 0.0, end: Optional[float] = None,
             pixel: str = "rgb24", hardware: Optional[bool] = None, threads: int = 0) -> np.ndarray:
    """Every frame in the range. Only meant for thumbnail sizes."""
    frames = [frame for _, frame in read_frames(stream, size, start, end, pixel, hardware=hardware,
                                                threads=threads)]
    if not frames:
        raise DecodeError(f"no frames decoded: {stream.path.name}")
    return np.stack(frames)
