from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from auto_amv.pipeline.timeline_qa import inspect_timeline

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _clip(path: Path, color: str, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x180:d={seconds}:r=24",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _tone(path: Path, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_inspect_timeline_finds_short_flash_island(tmp_path: Path) -> None:
    red_a = tmp_path / "red_a.mp4"
    flash = tmp_path / "flash.mp4"
    red_b = tmp_path / "red_b.mp4"
    audio = tmp_path / "tone.wav"
    _clip(red_a, "red", 1.5)
    _clip(flash, "lime", 0.125)
    _clip(red_b, "blue", 1.5)
    joined = tmp_path / "joined.mp4"
    concat = tmp_path / "concat.txt"
    concat.write_text(
        "file '" + red_a.as_posix() + "'\nfile '" + flash.as_posix() + "'\nfile '" + red_b.as_posix() + "'\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(joined)],
        check=True,
        capture_output=True,
    )
    _tone(audio, 3.2)
    report = inspect_timeline(
        joined,
        tmp_path / "qa",
        audio_path=audio,
        plan={"clips": [{"timeline_start": 0.0}, {"timeline_start": 1.5}, {"timeline_start": 1.625}]},
        rhythm={"duration": 3.2, "beat_times": [1.5, 2.0, 2.5], "onset_times": [1.5]},
    )
    assert report["flash_count"] >= 1
    assert report["flash_islands"][0]["frames"] <= 4
    assert (tmp_path / "qa" / "color_spectrum_compare.png").exists()
    assert (tmp_path / "qa" / "spectrogram.png").exists()
    assert any(item["on_beat"] for item in report["planned_cuts"])
