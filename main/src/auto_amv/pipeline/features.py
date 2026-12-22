from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def score_scenes(video_path: Path, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"unable to open video: {video_path.name}")
    scored = []
    try:
        for scene in scenes:
            mid = (float(scene["start_time"]) + float(scene["end_time"])) / 2
            capture.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
            ok, frame = capture.read()
            features = _frame_features(frame) if ok and frame is not None else _empty_features()
            scored.append({**scene, "features": features, "visual_score": features["visual_score"]})
    finally:
        capture.release()
    return scored


def _frame_features(frame: np.ndarray) -> dict[str, float]:
    resized = cv2.resize(frame, (160, 90))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    saturation = float(np.mean(hsv[:, :, 1]))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    brightness_score = 1.0 - min(abs(brightness - 118.0) / 118.0, 1.0)
    contrast_score = min(contrast / 64.0, 1.0)
    sharpness_score = min(sharpness / 180.0, 1.0)
    saturation_score = min(saturation / 140.0, 1.0)
    edge_score = min(edge_density / 0.18, 1.0)
    visual_score = (
        brightness_score * 0.2
        + contrast_score * 0.2
        + sharpness_score * 0.25
        + saturation_score * 0.15
        + edge_score * 0.2
    )
    return {
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "sharpness": round(sharpness, 3),
        "saturation": round(saturation, 3),
        "edge_density": round(edge_density, 4),
        "visual_score": round(visual_score, 4),
    }


def _empty_features() -> dict[str, float]:
    return {
        "brightness": 0.0,
        "contrast": 0.0,
        "sharpness": 0.0,
        "saturation": 0.0,
        "edge_density": 0.0,
        "visual_score": 0.2,
    }
