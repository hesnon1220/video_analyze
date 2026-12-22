from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from auto_amv.pipeline.probe import probe_media


def _histogram(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def detect_scenes(video_path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    settings = config.get("scene_detection", {})
    sample_fps = float(settings.get("sample_fps", 6))
    resize_width = int(settings.get("resize_width", 160))
    threshold = float(settings.get("threshold", 0.35))
    min_scene_length = float(settings.get("min_scene_length", 1.2))

    info = probe_media(video_path)
    duration = float(info["duration"] or 0.0)
    fps = float(info["fps"] or 24.0)
    if duration <= 0:
        raise ValueError(f"unable to read duration: {video_path.name}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"unable to open video: {video_path.name}")

    step = max(1, int(round(fps / max(sample_fps, 1.0))))
    samples: list[tuple[float, np.ndarray]] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                height, width = frame.shape[:2]
                scale = resize_width / max(width, 1)
                resized = cv2.resize(frame, (resize_width, max(1, int(height * scale))))
                timestamp = frame_index / fps
                samples.append((timestamp, _histogram(resized)))
            frame_index += 1
    finally:
        capture.release()

    if not samples:
        return [
            {
                "id": 0,
                "start_time": 0.0,
                "end_time": duration,
                "duration": duration,
            }
        ]

    cut_times = [0.0]
    previous = samples[0][1]
    for timestamp, hist in samples[1:]:
        distance = float(cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA))
        if distance >= threshold and (timestamp - cut_times[-1]) >= min_scene_length:
            cut_times.append(timestamp)
        previous = hist
    if duration - cut_times[-1] < min_scene_length and len(cut_times) > 1:
        cut_times.pop()
    cut_times.append(duration)

    scenes: list[dict[str, Any]] = []
    for index in range(len(cut_times) - 1):
        start = cut_times[index]
        end = cut_times[index + 1]
        scenes.append(
            {
                "id": index,
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "duration": round(end - start, 3),
            }
        )
    return scenes
