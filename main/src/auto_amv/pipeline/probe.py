from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.core.portable import open_process, run_process


class MediaProbeError(RuntimeError):
    pass


def run_command(
    args: list[str],
    timeout: int,
    cwd: Optional[str] = None,
    poll: Optional[Callable[[], None]] = None,
) -> subprocess.CompletedProcess[str]:
    """`poll` runs about twice a second while the command is still working."""
    from auto_amv.core.cancellation import check_cancelled, interruptible

    check_cancelled()
    if poll is not None or interruptible():
        return _run_cancellable(args, timeout, cwd, poll)
    try:
        completed = run_process(
            args,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            cwd=cwd,
        )
    except FileNotFoundError as exc:
        raise MediaProbeError(f"command not found: {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError(f"command timed out: {args[0]}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise MediaProbeError(detail or f"{args[0]} failed with code {completed.returncode}")
    return completed


def _run_cancellable(
    args: list[str],
    timeout: int,
    cwd: Optional[str] = None,
    poll: Optional[Callable[[], None]] = None,
) -> subprocess.CompletedProcess[str]:
    import time

    from auto_amv.core.cancellation import check_cancelled

    try:
        process = open_process(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
            cwd=cwd,
        )
    except FileNotFoundError as exc:
        raise MediaProbeError(f"command not found: {args[0]}") from exc
    deadline = time.monotonic() + timeout
    try:
        while True:
            check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MediaProbeError(f"command timed out: {args[0]}")
            try:
                stdout, stderr = process.communicate(timeout=min(0.5, remaining))
                break
            except subprocess.TimeoutExpired:
                if poll is not None:
                    poll()
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.communicate()
        raise
    if process.returncode != 0:
        detail = (stderr or stdout or "").strip()
        raise MediaProbeError(detail or f"{args[0]} failed with code {process.returncode}")
    return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)


def probe_media(path: Path, timeout: int = 30) -> dict[str, Any]:
    completed = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=timeout,
    )
    payload = json.loads(completed.stdout or "{}")
    fmt = payload.get("format") or {}
    duration = float(fmt.get("duration") or 0.0)
    streams = payload.get("streams") or []
    video_stream = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio_stream = next((item for item in streams if item.get("codec_type") == "audio"), None)
    fps = 0.0
    width = 0
    height = 0
    if video_stream:
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
        if isinstance(rate, str) and "/" in rate:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den) if float(den) else 0.0
        else:
            fps = float(rate or 0.0)
        if not duration:
            duration = float(video_stream.get("duration") or 0.0)
    if audio_stream and not duration:
        duration = float(audio_stream.get("duration") or 0.0)
    return {
        "path": str(path),
        "duration": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
    }
