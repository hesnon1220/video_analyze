from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.resources import scene_workers
from auto_amv.pipeline import inference
from auto_amv.pipeline.scene_pool import map_scene_chunks
from auto_amv.pipeline.stems import resolve_onnx_model

logger = logging.getLogger(__name__)
CONFIDENCE = 0.25
NMS_IOU = 0.45
EMPTY_SCORE = 0.15
_detectors: dict[tuple[str, bool], "PersonDetector"] = {}
_detector_lock = threading.Lock()


def score_characters(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    detector = load_detector(config)

    def process_chunk(path: Path, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"unable to open video: {path.name}")
        scored = []
        try:
            for scene in chunk:
                check_cancelled()
                mid = (float(scene["start_time"]) + float(scene["end_time"])) / 2
                capture.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
                ok, frame = capture.read()
                scored.append({**scene, **character_fields(frame if ok else None, detector)})
        finally:
            capture.release()
        return scored

    return map_scene_chunks(video_path, scenes, process_chunk, scene_workers(config))


def load_detector(config: dict[str, Any]) -> Optional["PersonDetector"]:
    return _load_detector(config) if (config.get("runtime") or {}).get("enable_yolo") else None


def character_fields(frame: Optional[np.ndarray], detector: Optional["PersonDetector"]) -> dict[str, Any]:
    if frame is None:
        return {"character_score": 0.2, "character_method": "none"}
    center_score = score_character_frame(frame)
    if detector is not None:
        person_score = _person_score(detector, frame)
        if person_score is not None:
            return {"character_score": round(0.35 * center_score + 0.65 * person_score, 4),
                    "character_method": "yolox"}
    return {"character_score": center_score, "character_method": "center"}


def blend_presence(scene: dict[str, Any]) -> dict[str, Any]:
    """Let the semantic reading of whether people are present support the character score."""
    presence = scene.get("presence")
    if presence is None or scene.get("character_method") in (None, "none"):
        return scene
    weight = 0.25 if scene["character_method"] == "yolox" else 0.5
    score = (1 - weight) * float(scene["character_score"]) + weight * float(presence)
    return {**scene, "character_score": round(score, 4)}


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


def preprocess(frame: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Letterbox a BGR frame into the top-left corner, as YOLOX expects."""
    height, width = frame.shape[:2]
    ratio = min(size / height, size / width)
    new_w = min(size, max(1, int(width * ratio)))
    new_h = min(size, max(1, int(height * ratio)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def make_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        ys, xs = np.mgrid[0:n, 0:n]
        cells.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


def decode(output: np.ndarray, grid: np.ndarray, strides: np.ndarray, ratio: float,
           width: int, height: int) -> list[tuple[float, float, float, float, float]]:
    """Return (x1, y1, x2, y2, confidence) for people in original frame pixels."""
    # Column 4 is objectness and column 5 is the COCO "person" class.
    scores = output[:, 4] * output[:, 5]
    keep = np.flatnonzero(scores >= CONFIDENCE)
    if not len(keep):
        return []
    scores = scores[keep]
    center = (output[keep, :2] + grid[keep]) * strides[keep]
    half = np.exp(np.minimum(output[keep, 2:4], 10.0)) * strides[keep] / 2
    low = (center - half) / ratio
    high = (center + half) / ratio
    limit = np.array([width, height], dtype=np.float32)
    low = np.clip(low, 0, limit)
    high = np.clip(high, 0, limit)
    rects = np.concatenate((low, high - low), axis=1)
    chosen = cv2.dnn.NMSBoxes(rects.tolist(), scores.astype(float).tolist(), 0.0, NMS_IOU)
    return [(*map(float, low[i]), *map(float, high[i]), float(scores[i])) for i in np.asarray(chosen).reshape(-1)]


class PersonDetector:
    def __init__(self, path: Path, use_gpu: bool):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.device = "cuda" if use_gpu and inference.cuda_available() else "cpu"
        try:
            self.session = inference.create_session(self.path, self.device)
        except Exception as exc:
            if self.device == "cpu":
                raise
            logger.warning("person detector could not start on GPU (%s), using CPU", type(exc).__name__)
            self._to_cpu()
        spec = self.session.get_inputs()[0]
        self.input = spec.name
        self.size = int(spec.shape[2])
        self.grid, self.strides = make_grid(self.size)
        if self.session.get_outputs()[0].shape[1] != len(self.grid):
            raise ValueError("unexpected detector output")

    def _to_cpu(self) -> None:
        self.session = None
        self.device = "cpu"
        self.session = inference.create_session(self.path, "cpu")

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        batch, ratio = preprocess(frame, self.size)
        with self._lock:
            try:
                output = self.session.run(None, {self.input: batch})[0]
            except Exception:
                if self.device == "cpu":
                    raise
                logger.warning("GPU person detection failed, retrying on CPU")
                self._to_cpu()
                output = self.session.run(None, {self.input: batch})[0]
        height, width = frame.shape[:2]
        return decode(output[0], self.grid, self.strides, ratio, width, height)


def _load_detector(config: dict[str, Any]) -> Optional[PersonDetector]:
    if not inference.runtime_available():
        logger.warning("ONNX Runtime unavailable, fallback to center scoring")
        return None
    path = resolve_onnx_model(inference.DETECTOR_MODEL, config, check_cancelled)
    if path is None:
        logger.warning("person detector model missing, fallback to center scoring")
        return None
    use_gpu = bool((config.get("runtime") or {}).get("enable_gpu", True))
    key = (str(path), use_gpu)
    with _detector_lock:
        if key not in _detectors:
            try:
                _detectors[key] = PersonDetector(path, use_gpu)
            except Exception as exc:
                logger.warning("person detector failed to load (%s), fallback to center scoring", type(exc).__name__, extra={"report": True})
                return None
        return _detectors[key]


def _person_score(detector: PersonDetector, frame: np.ndarray) -> Optional[float]:
    try:
        boxes = detector.detect(frame)
    except Exception as exc:
        logger.warning("person detection failed: %s", type(exc).__name__, extra={"report": True})
        return None
    height, width = frame.shape[:2]
    area = float(max(height * width, 1))
    best = EMPTY_SCORE
    for x1, y1, x2, y2, conf in boxes:
        coverage = min(max(0.0, (x2 - x1) * (y2 - y1)) / area, 1.0)
        best = max(best, min(1.0, 0.35 + conf * 0.35 + coverage * 0.8))
    return round(best, 4)
