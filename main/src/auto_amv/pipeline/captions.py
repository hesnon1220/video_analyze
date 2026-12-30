from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.resources import scene_workers
from auto_amv.pipeline.scene_pool import map_scene_chunks


def describe_scenes(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    def process_chunk(path: Path, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"unable to open video: {path.name}")
        described = []
        try:
            for scene in chunk:
                start = float(scene["start_time"])
                end = float(scene["end_time"])
                frames = _sample_frames(capture, start, end)
                features = _describe_frames(frames)
                described.append({**scene, **features})
        finally:
            capture.release()
        return described

    return map_scene_chunks(video_path, scenes, process_chunk, scene_workers(config))


CAPTION_RATIOS = (0.15, 0.35, 0.5, 0.65, 0.85)


def _sample_frames(capture: cv2.VideoCapture, start: float, end: float) -> list[np.ndarray]:
    stamps = [start + (end - start) * ratio for ratio in CAPTION_RATIOS]
    frames = []
    for stamp in stamps:
        check_cancelled()
        capture.set(cv2.CAP_PROP_POS_MSEC, max(stamp, 0.0) * 1000)
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
    return frames


def _describe_frames(frames: list[np.ndarray]) -> dict[str, Any]:
    if not frames:
        return {
            "motion": 0.0,
            "shot_scale": "unknown",
            "mood": "neutral",
            "caption": "無法讀取畫面",
            "caption_source": "heuristic",
            "static": True,
        }

    resized = [cv2.resize(frame, (160, 90)) for frame in frames]
    motion = 0.0
    if len(resized) >= 2:
        deltas = []
        for previous, current in zip(resized, resized[1:]):
            prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
            curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            deltas.append(float(np.mean(cv2.absdiff(prev_gray, curr_gray))) / 255.0)
        motion = sum(deltas) / len(deltas)

    mid = resized[len(resized) // 2]
    gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(mid, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(gray))
    saturation = float(np.mean(hsv[:, :, 1]))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))
    center = gray[20:70, 40:120]
    center_edges = cv2.Canny(center, 50, 150) if center.size else edges
    center_density = float(np.mean(center_edges > 0))

    if center_density > 0.16 and edge_density < 0.2:
        shot_scale = "close"
    elif edge_density > 0.2:
        shot_scale = "wide"
    else:
        shot_scale = "medium"

    if brightness < 70:
        mood = "dark"
    elif saturation > 120 and brightness > 110:
        mood = "vivid"
    elif motion > 0.08:
        mood = "tense"
    else:
        mood = "calm"

    motion_label = "動作大" if motion > 0.08 else "動作小"
    caption = f"{_scale_text(shot_scale)}，{_mood_text(mood)}，{motion_label}"
    return {
        "motion": round(motion, 4),
        "shot_scale": shot_scale,
        "mood": mood,
        "caption": caption,
        "caption_source": "heuristic",
        "static": motion < 0.018,
    }


describe_frames = _describe_frames


def _scale_text(shot_scale: str) -> str:
    return {"close": "近景", "medium": "中景", "wide": "遠景"}.get(shot_scale, "鏡頭")


def _mood_text(mood: str) -> str:
    return {"dark": "偏暗", "vivid": "色彩鮮明", "tense": "緊湊", "calm": "平穩"}.get(mood, "中性")
