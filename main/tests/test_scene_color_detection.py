from pathlib import Path

import cv2
import numpy as np

from auto_amv.pipeline.scene_detector import detect_scenes


def _write(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 90))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def _solid(color: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    frame[:] = color
    return frame


CONFIG = {"scene_detection": {"sample_fps": 6, "threshold": 0.35, "min_scene_length": 1.2, "tail_trim_sec": 0.5}}


def test_similar_brightness_color_change_splits_scene(tmp_path: Path):
    # Different colors with nearly identical grayscale brightness.
    first = _solid((150, 100, 100))
    second = _solid((0, 118, 150))
    frames = [first] * 120 + [second] * 120
    scenes = detect_scenes(_write(tmp_path / "color.avi", frames), CONFIG)
    assert len(scenes) == 2
    assert abs(scenes[1]["start_time"] - 5.0) < 0.1
    assert abs(scenes[0]["end_time"] - 4.5) < 0.1


def test_gradual_transition_is_excluded(tmp_path: Path):
    first = _solid((40, 60, 180)).astype(np.float32)
    second = _solid((180, 150, 40)).astype(np.float32)
    frames = [first.astype(np.uint8)] * 96
    for index in range(24):
        alpha = (index + 1) / 24
        frames.append((first * (1 - alpha) + second * alpha).astype(np.uint8))
    frames += [second.astype(np.uint8)] * 120
    scenes = detect_scenes(_write(tmp_path / "gradual.avi", frames), CONFIG)
    assert len(scenes) == 2
    assert scenes[0]["end_time"] <= 4.2
    assert scenes[1]["start_time"] >= 4.7


def test_static_scene_and_brief_flash_stay_together(tmp_path: Path):
    base = _solid((60, 90, 120))
    frames = [base.copy() for _ in range(144)]
    for index in range(72, 76):
        frames[index] = _solid((255, 255, 255))
    scenes = detect_scenes(_write(tmp_path / "flash.avi", frames), CONFIG)
    assert len(scenes) == 1


def test_small_moving_object_does_not_split_scene(tmp_path: Path):
    frames = []
    for index in range(144):
        frame = _solid((70, 80, 90))
        x = 10 + index % 120
        frame[35:50, x : x + 12] = (220, 220, 220)
        frames.append(frame)
    scenes = detect_scenes(_write(tmp_path / "motion.avi", frames), CONFIG)
    assert len(scenes) == 1
