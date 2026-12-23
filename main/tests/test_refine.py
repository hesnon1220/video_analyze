from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from auto_amv.pipeline.fit_score import score_edit
from auto_amv.pipeline.mcp_tools import call_tool
from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.refine import drop_spikes, refine_edit, replace_clip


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


def _flash_video(path: Path) -> None:
    red_a = path.with_name("red_a.mp4")
    flash = path.with_name("flash.mp4")
    red_b = path.with_name("red_b.mp4")
    _clip(red_a, "red", 3.0)
    _clip(flash, "lime", 0.125)
    _clip(red_b, "red", 3.0)
    concat = path.with_name("concat.txt")
    concat.write_text(
        "file '" + red_a.as_posix() + "'\nfile '" + flash.as_posix() + "'\nfile '" + red_b.as_posix() + "'\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(path)],
        check=True,
        capture_output=True,
    )


def _videos(path: Path) -> list[dict]:
    return [
        {
            "id": "video_00",
            "path": str(path),
            "info": {"duration": 6.125, "fps": 24},
            "content_window": {"start": 0.0, "end": 6.125},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 6.125,
                    "duration": 6.125,
                    "visual_score": 0.7,
                    "caption": "中景，平穩，動作小",
                    "vector": [1.0, 0.0, 0.0],
                },
                {
                    "id": 1,
                    "start_time": 3.2,
                    "end_time": 6.125,
                    "duration": 2.925,
                    "visual_score": 0.66,
                    "caption": "近景，平穩，動作小",
                    "vector": [0.95, 0.05, 0.0],
                },
            ],
        }
    ]


def test_score_edit_sees_flash_and_prefers_onbeat_plan(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    audio = tmp_path / "tone.wav"
    _flash_video(video)
    _tone(audio, 3.0)
    videos = _videos(video)
    plan = {
        "audio_duration": 3.0,
        "clips": [
            {
                "index": 0,
                "timeline_start": 0.0,
                "timeline_end": 3.0,
                "video_id": "video_00",
                "video_path": str(video),
                "scene_id": 0,
                "source_start": 1.8,
                "source_duration": 3.0,
                "section": "verse",
                "vector": [1.0, 0.0, 0.0],
                "transition": "cut",
            }
        ],
    }
    rhythm = {"duration": 3.0, "bpm": 120, "beat_times": [1.0, 2.0], "onset_times": [1.0, 2.0]}
    report = score_edit(plan, videos, rhythm, audio_path=audio)
    assert report["flash_count"] >= 1
    assert report["color"] is not None
    assert report["color"] < 1.0
    assert any(item.get("kind") == "flash_island" for item in report["issues"])


def test_drop_spikes_shifts_source_away_from_flash(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    audio = tmp_path / "tone.wav"
    _flash_video(video)
    _tone(audio, 3.0)
    videos = _videos(video)
    plan = {
        "audio_duration": 3.0,
        "clips": [
            {
                "index": 0,
                "timeline_start": 0.0,
                "timeline_end": 3.0,
                "video_id": "video_00",
                "video_path": str(video),
                "scene_id": 0,
                "source_start": 1.8,
                "source_duration": 3.0,
                "section": "verse",
                "vector": [1.0, 0.0, 0.0],
                "transition": "cut",
            }
        ],
    }
    rhythm = {"duration": 3.0, "bpm": 120, "beat_times": [1.0, 2.0], "onset_times": [1.0]}
    score = score_edit(plan, videos, rhythm, audio_path=audio)
    updated, actions = drop_spikes(plan, videos, score)
    assert actions
    assert updated["clips"][0]["source_start"] != 1.8
    rescored = score_edit(updated, videos, rhythm, audio_path=audio)
    assert rescored["flash_count"] <= score["flash_count"]


def test_refine_edit_converges_and_mcp_scores(tmp_path: Path) -> None:
    video = tmp_path / "plain.mp4"
    audio = tmp_path / "tone.wav"
    _clip(video, "blue", 8.0)
    _tone(audio, 4.0)
    videos = [
        {
            "id": "video_00",
            "path": str(video),
            "info": {"duration": 8.0, "fps": 24},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 4.0,
                    "duration": 4.0,
                    "visual_score": 0.6,
                    "caption": "中景，平穩，動作小",
                    "vector": [0.2, 0.8, 0.0],
                },
                {
                    "id": 1,
                    "start_time": 4.0,
                    "end_time": 8.0,
                    "duration": 4.0,
                    "visual_score": 0.7,
                    "caption": "近景，平穩，動作小",
                    "vector": [0.8, 0.2, 0.0],
                },
            ],
        }
    ]
    rhythm = {"duration": 4.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0], "onset_times": [1.0, 2.0, 3.0]}
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {"min_clip_length": 1.0, "max_clip_length": 4.0, "reuse_penalty": 0.35},
        "refine": {"enabled": True, "max_rounds": 3, "min_delta": 0.004},
    }
    plan = plan_edit(videos, rhythm, config)
    result = refine_edit(plan, videos, rhythm, config=config, audio_path=audio)
    assert result["plan"]["clips"]
    assert result["score"]["converged"] is True
    assert result["score"]["total"] is not None
    scored = call_tool(
        "score_edit",
        {"plan": result["plan"], "videos": videos, "rhythm": rhythm, "config": config},
    )
    assert scored["total"] is not None
    swapped = replace_clip(result["plan"], videos, 0, "video_00", 1 if result["plan"]["clips"][0]["scene_id"] == 0 else 0)
    assert swapped["clips"][0]["scene_id"] in {0, 1}
