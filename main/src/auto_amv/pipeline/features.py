from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.resources import scene_workers
from auto_amv.pipeline.scene_pool import map_scene_chunks
from auto_amv.pipeline.similarity import (
    representative_frame,
    scene_is_interstitial,
    signature_from_frame,
)
from auto_amv.pipeline.textcheck import TEXT_CHECK_VERSION, scene_text_flags

WORK_FRAME_WIDTH = 1280
ProgressFn = Callable[[int, int], None]


def score_scenes(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    progress: Optional[ProgressFn] = None,
) -> list[dict[str, Any]]:
    threshold = float(((config or {}).get("editing") or {}).get("text_threshold", 0.72))
    total = len(scenes)
    done = 0
    lock = threading.Lock()

    def process_chunk(path: Path, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal done
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"unable to open video: {path.name}")
        scored = []
        try:
            for scene in chunk:
                check_cancelled()
                frames = _sample_scene_frames(capture, scene)
                scored.append({**scene, **quality_fields(frames), **rule_text_fields(frames, threshold)})
                if progress and total:
                    with lock:
                        done += 1
                        current = done
                    if current == total or current % 8 == 0:
                        progress(current, total)
        finally:
            capture.release()
        return scored

    return map_scene_chunks(video_path, scenes, process_chunk, scene_workers(config))


def refresh_scene_text(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    threshold = float(((config or {}).get("editing") or {}).get("text_threshold", 0.72))

    def process_chunk(path: Path, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"unable to open video: {path.name}")
        refreshed = []
        try:
            for scene in chunk:
                check_cancelled()
                refreshed.append(with_text(scene, rule_text_fields(_sample_scene_frames(capture, scene), threshold)))
        finally:
            capture.release()
        return refreshed

    return map_scene_chunks(video_path, scenes, process_chunk, scene_workers(config))


QUALITY_RATIOS = (0.08, 0.22, 0.36, 0.5, 0.64, 0.78, 0.92)


def quality_fields(frames: list[np.ndarray]) -> dict[str, Any]:
    frame = representative_frame(frames)
    features = _frame_features(frame) if frame is not None else _empty_features()
    item: dict[str, Any] = {
        "features": features,
        "visual_score": features["visual_score"],
        "interstitial": scene_is_interstitial(frames),
    }
    if frame is not None:
        item["signature"] = signature_from_frame(frame)
    return item


def rule_text_fields(frames: list[np.ndarray], threshold: float) -> dict[str, Any]:
    flags = scene_text_flags(frames, threshold=threshold)
    return {"text_score": flags["text_score"], "has_text": flags["has_text"],
            "text_version": TEXT_CHECK_VERSION, "text_method": "rules"}


def with_text(scene: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    item = {k: v for k, v in scene.items() if k != "text_samples"}
    item.update(fields)
    return item


def _sample_scene_frames(capture: cv2.VideoCapture, scene: dict[str, Any]) -> list[np.ndarray]:
    start = float(scene["start_time"])
    end = float(scene["end_time"])
    frames = []
    for ratio in QUALITY_RATIOS:
        check_cancelled()
        stamp = start + max(end - start, 0.0) * ratio
        capture.set(cv2.CAP_PROP_POS_MSEC, max(stamp, 0.0) * 1000)
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(_working_frame(frame))
    return frames


def _working_frame(frame: np.ndarray) -> np.ndarray:
    width = int(frame.shape[1])
    if width <= WORK_FRAME_WIDTH:
        return frame
    height = max(1, int(round(frame.shape[0] * WORK_FRAME_WIDTH / width)))
    return cv2.resize(frame, (WORK_FRAME_WIDTH, height), interpolation=cv2.INTER_AREA)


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
