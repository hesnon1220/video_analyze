from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.core.resources import scene_workers
from auto_amv.pipeline.capabilities import yolo_weights_path
from auto_amv.pipeline.scene_pool import map_scene_chunks

logger = logging.getLogger(__name__)
_YOLO_MODEL = None
_YOLO_FAILED = False
_YOLO_LOCK = threading.Lock()
_ENABLE_GPU = True


def score_characters(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    runtime = config.get("runtime") or {}
    global _ENABLE_GPU
    _ENABLE_GPU = bool(runtime.get("enable_gpu", True))
    use_yolo = bool(runtime.get("enable_yolo"))
    models_dir = Path(runtime.get("models_dir") or "models")
    detector = _load_yolo(models_dir) if use_yolo else None

    def process_chunk(path: Path, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"unable to open video: {path.name}")
        scored = []
        try:
            for scene in chunk:
                mid = (float(scene["start_time"]) + float(scene["end_time"])) / 2
                capture.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
                ok, frame = capture.read()
                if not ok or frame is None:
                    scored.append(
                        {
                            **scene,
                            "character_score": 0.2,
                            "character_method": "none",
                        }
                    )
                    continue
                center_score = score_character_frame(frame)
                method = "center"
                character_score = center_score
                if detector is not None:
                    yolo_score = _yolo_person_score(detector, frame)
                    if yolo_score is not None:
                        character_score = round(0.35 * center_score + 0.65 * yolo_score, 4)
                        method = "yolo"
                scored.append(
                    {
                        **scene,
                        "character_score": character_score,
                        "character_method": method,
                    }
                )
        finally:
            capture.release()
        return scored

    return map_scene_chunks(video_path, scenes, process_chunk, scene_workers(config))


def score_character_frame(frame: np.ndarray) -> float:
    height, width = frame.shape[:2]
    top = int(height * 0.12)
    bottom = max(top + 1, int(height * 0.92))
    left = int(width * 0.18)
    right = max(left + 1, int(width * 0.82))
    center = frame[top:bottom, left:right]
    if center.size == 0:
        return 0.2

    resized = cv2.resize(center, (160, 90))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    saturation = float(np.mean(hsv[:, :, 1]))
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    contrast_score = min(contrast / 64.0, 1.0)
    sharpness_score = min(sharpness / 180.0, 1.0)
    saturation_score = min(saturation / 140.0, 1.0)
    edge_score = min(edge_density / 0.18, 1.0)
    score = (
        contrast_score * 0.3
        + sharpness_score * 0.3
        + saturation_score * 0.2
        + edge_score * 0.2
    )
    return round(score, 4)


def _load_yolo(models_dir: Path) -> Optional[Any]:
    global _YOLO_MODEL, _YOLO_FAILED
    if _YOLO_FAILED:
        return None
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    weights = yolo_weights_path(models_dir)
    if not weights.exists():
        logger.warning("YOLO weights missing, fallback to center scoring")
        _YOLO_FAILED = True
        return None
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("YOLO library unavailable, fallback to center scoring: %s", exc)
        _YOLO_FAILED = True
        return None
    try:
        _YOLO_MODEL = YOLO(str(weights))
        device = _infer_device()
        try:
            _YOLO_MODEL.to(device)
        except Exception as exc:
            logger.warning("YOLO could not move to %s, using CPU: %s", device, exc)
        return _YOLO_MODEL
    except Exception as exc:  # pragma: no cover - model load can fail
        logger.warning("YOLO model failed to load, fallback to center scoring: %s", exc)
        _YOLO_FAILED = True
        return None


def _infer_device() -> str:
    if not _ENABLE_GPU:
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _yolo_person_score(model: Any, frame: np.ndarray) -> Optional[float]:
    try:
        device = _infer_device()
        with _YOLO_LOCK:
            try:
                results = model.predict(frame, verbose=False, classes=[0], device=device)
            except Exception:
                if device == "cpu":
                    raise
                logger.warning("YOLO GPU inference failed, retrying on CPU")
                results = model.predict(frame, verbose=False, classes=[0], device="cpu")
    except Exception as exc:  # pragma: no cover - inference fallback
        logger.warning("YOLO inference failed: %s", exc)
        return None
    if not results:
        return 0.15
    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return 0.15
    height, width = frame.shape[:2]
    area = float(max(height * width, 1))
    best = 0.15
    for box in boxes:
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        box_area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
        coverage = min(box_area / area, 1.0)
        best = max(best, min(1.0, 0.35 + conf * 0.35 + coverage * 0.8))
    return round(best, 4)
