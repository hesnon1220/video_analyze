from pathlib import Path

import cv2
import numpy as np

from auto_amv.pipeline.captions import describe_scenes
from auto_amv.pipeline.scene_detector import detect_scenes


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 8) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_histogram_scenes_include_method(tmp_path: Path) -> None:
    dark = np.zeros((90, 160, 3), dtype=np.uint8)
    bright = np.full((90, 160, 3), 220, dtype=np.uint8)
    video_path = tmp_path / "cuts.mp4"
    _write_video(video_path, [dark] * 16 + [bright] * 16)
    scenes = detect_scenes(video_path, {"scene_detection": {"sample_fps": 8, "min_scene_length": 0.8}})
    assert scenes
    assert all(scene["scene_method"] == "histogram" for scene in scenes)
    assert scenes[0]["start_time"] == 0.0
    assert scenes[-1]["end_time"] > 3.0
    assert abs(scenes[0]["detected_end_time"] - 2.0) <= 0.15
    for scene in scenes:
        assert scene["end_time"] == round(scene["detected_end_time"] - 0.5, 3)
    assert scenes[1]["start_time"] == scenes[0]["detected_end_time"]

    untrimmed = detect_scenes(
        video_path,
        {"scene_detection": {"sample_fps": 8, "min_scene_length": 0.8, "tail_trim_sec": 0}},
    )
    assert abs(untrimmed[0]["end_time"] - 2.0) <= 0.15


def test_describe_scenes_writes_caption_fields(tmp_path: Path) -> None:
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    frame[20:70, 50:110] = (40, 180, 220)
    video_path = tmp_path / "shot.mp4"
    _write_video(video_path, [frame] * 16)
    described = describe_scenes(
        video_path,
        [{"id": 0, "start_time": 0.0, "end_time": 2.0, "duration": 2.0, "scene_method": "histogram"}],
    )
    assert described[0]["caption_source"] == "heuristic"
    assert described[0]["shot_scale"] in {"close", "medium", "wide"}
    assert described[0]["mood"] in {"dark", "vivid", "tense", "calm"}
    assert described[0]["caption"]
    assert "motion" in described[0]
