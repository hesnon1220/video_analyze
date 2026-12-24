from pathlib import Path

import cv2
import numpy as np

from auto_amv.pipeline.edit_schema import EditSchemaError, validate_edit
from auto_amv.pipeline.features import _working_frame, score_scenes
from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.similarity import (
    drop_interstitial_scenes,
    is_interstitial_frame,
    scenes_are_duplicate,
    signature_from_frame,
)


def _solid(color: tuple[int, int, int], size: tuple[int, int] = (90, 160)) -> np.ndarray:
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


def _pattern(seed: int) -> np.ndarray:
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    frame[:, :] = (20 + seed * 30, 40, 180 - seed * 20)
    cv2.rectangle(frame, (10 + seed * 8, 12), (70 + seed * 8, 70), (240, 220, 40), -1)
    cv2.circle(frame, (120, 30 + seed * 10), 16, (30, 30, 220), -1)
    return frame


def test_identical_frames_are_duplicates() -> None:
    frame = _pattern(1)
    signature = signature_from_frame(frame)
    left = {"id": 1, "signature": signature}
    right = {"id": 8, "signature": signature_from_frame(frame.copy())}
    assert scenes_are_duplicate(left, right, "video_00", "video_01")


def test_different_frames_are_not_duplicates() -> None:
    left = {"id": 1, "signature": signature_from_frame(_pattern(0))}
    right = {"id": 2, "signature": signature_from_frame(_pattern(3))}
    assert not scenes_are_duplicate(left, right, "video_00", "video_00")


def test_black_card_is_interstitial_but_dark_story_is_not() -> None:
    card = np.zeros((90, 160, 3), dtype=np.uint8)
    cv2.putText(card, "NEXT", (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    dark_story = np.zeros((90, 160, 3), dtype=np.uint8)
    dark_story[20:80, 50:120] = (40, 40, 180)
    assert is_interstitial_frame(card)
    assert is_interstitial_frame(np.zeros((90, 160, 3), dtype=np.uint8))
    assert not is_interstitial_frame(dark_story)
    assert not is_interstitial_frame(_solid((210, 210, 210)))


def test_score_scenes_marks_interstitial_card(tmp_path: Path) -> None:
    video_path = tmp_path / "card.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (160, 90))
    story = _pattern(1)
    card = np.zeros((90, 160, 3), dtype=np.uint8)
    cv2.putText(card, "NEXT", (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    for _ in range(8):
        writer.write(story)
    for _ in range(8):
        writer.write(card)
    writer.release()

    scenes = [
        {"id": 0, "start_time": 0.0, "end_time": 1.0, "duration": 1.0},
        {"id": 1, "start_time": 1.0, "end_time": 2.0, "duration": 1.0},
    ]
    seen = []
    scored = score_scenes(video_path, scenes, progress=lambda done, total: seen.append((done, total)))
    assert scored[0]["interstitial"] is False
    assert scored[0]["signature"]["thumb"]
    kept = drop_interstitial_scenes(scored)
    assert [scene["id"] for scene in kept] == [0]
    assert seen[-1] == (2, 2)


def test_working_frame_downscales_wide_source() -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = _working_frame(frame)
    assert resized.shape[1] == 1280
    assert resized.shape[0] == 720
    small = np.zeros((90, 160, 3), dtype=np.uint8)
    assert _working_frame(small).shape == small.shape


def test_plan_edit_skips_visual_duplicates() -> None:
    signature = signature_from_frame(_pattern(2))
    other = signature_from_frame(_pattern(4))
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 16.0},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 4.0,
                    "duration": 4.0,
                    "visual_score": 0.9,
                    "signature": signature,
                },
                {
                    "id": 1,
                    "start_time": 4.0,
                    "end_time": 8.0,
                    "duration": 4.0,
                    "visual_score": 0.88,
                    "signature": signature,
                },
                {
                    "id": 2,
                    "start_time": 8.0,
                    "end_time": 12.0,
                    "duration": 4.0,
                    "visual_score": 0.4,
                    "signature": other,
                },
                {
                    "id": 3,
                    "start_time": 12.0,
                    "end_time": 16.0,
                    "duration": 4.0,
                    "visual_score": 0.35,
                    "signature": signature_from_frame(_pattern(7)),
                },
            ],
        }
    ]
    rhythm = {"duration": 8.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "allow_reuse": False,
            "reuse_penalty": 0.35,
        },
    }
    plan = plan_edit(videos, rhythm, config)
    used = [clip["scene_id"] for clip in plan["clips"]]
    assert plan["clip_count"] >= 2
    assert not (0 in used and 1 in used)
    assert len(used) == len(set(used))


def test_validate_edit_rejects_repeated_shot() -> None:
    signature = signature_from_frame(_pattern(1))
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 8.0},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 4.0,
                    "duration": 4.0,
                    "signature": signature,
                },
                {
                    "id": 1,
                    "start_time": 4.0,
                    "end_time": 8.0,
                    "duration": 4.0,
                    "signature": signature,
                },
            ],
        }
    ]
    plan = {
        "clips": [
            {
                "index": 0,
                "timeline_start": 0.0,
                "timeline_end": 2.0,
                "video_id": "video_00",
                "video_path": "a.mp4",
                "scene_id": 0,
                "source_start": 0.0,
                "source_duration": 2.0,
            },
            {
                "index": 1,
                "timeline_start": 2.0,
                "timeline_end": 4.0,
                "video_id": "video_00",
                "video_path": "a.mp4",
                "scene_id": 1,
                "source_start": 4.0,
                "source_duration": 2.0,
            },
        ]
    }
    try:
        validate_edit(plan, videos, 4.0)
        assert False, "expected repeated shot rejection"
    except EditSchemaError as exc:
        assert "repeats" in str(exc)
