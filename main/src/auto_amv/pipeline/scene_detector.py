from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.pipeline.probe import probe_media

logger = logging.getLogger(__name__)


def detect_scenes(
    video_path: Path,
    config: dict[str, Any],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> list[dict[str, Any]]:
    runtime = config.get("runtime") or {}
    if runtime.get("enable_transnet"):
        modeled = _transnet_scenes(video_path, config)
        if modeled:
            return modeled
        logger.warning("TransNetV2 unavailable, fallback to histogram shot detection")
    return _histogram_scenes(video_path, config, start_time=start_time, end_time=end_time)


def _transnet_scenes(video_path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import transnetv2  # type: ignore  # pragma: no cover - optional dependency
    except Exception as exc:  # pragma: no cover
        logger.warning("TransNetV2 import failed: %s", exc)
        return []
    logger.warning("TransNetV2 adapter is reserved, fallback to histogram shot detection")
    return []


def _histogram(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def _histogram_scenes(
    video_path: Path,
    config: dict[str, Any],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> list[dict[str, Any]]:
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

    window_start = max(0.0, float(start_time or 0.0))
    window_end = duration if end_time is None else min(duration, float(end_time))
    if window_end <= window_start:
        window_start = 0.0
        window_end = duration

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"unable to open video: {video_path.name}")

    if window_start > 0:
        capture.set(cv2.CAP_PROP_POS_MSEC, window_start * 1000.0)

    step = max(1, int(round(fps / max(sample_fps, 1.0))))
    samples: list[tuple[float, np.ndarray, np.ndarray]] = []
    frame_index = int(round(window_start * fps))
    try:
        while True:
            timestamp = frame_index / fps
            if timestamp > window_end + 0.05:
                break
            if timestamp + 1e-3 < window_start or frame_index % step != 0:
                if not capture.grab():
                    break
                frame_index += 1
                continue
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            scale = resize_width / max(width, 1)
            resized = cv2.resize(frame, (resize_width, max(1, int(height * scale))))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            samples.append((timestamp, _histogram(resized), gray))
            frame_index += 1
    finally:
        capture.release()

    if not samples:
        return [_scene(0, window_start, window_end, "histogram")]

    cut_times = [window_start]
    previous_hist = samples[0][1]
    previous_gray = samples[0][2]
    for timestamp, hist, gray in samples[1:]:
        hist_distance = float(cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        frame_delta = float(np.mean(cv2.absdiff(previous_gray, gray))) / 255.0
        changed = hist_distance >= threshold or frame_delta >= 0.18
        if changed and (timestamp - cut_times[-1]) >= min_scene_length:
            cut_times.append(timestamp)
        previous_hist = hist
        previous_gray = gray
    cut_times = refine_cut_times(
        video_path,
        cut_times,
        fps=fps,
        sample_fps=sample_fps,
        threshold=threshold,
        resize_width=resize_width,
        min_scene_length=min_scene_length,
    )
    if window_end - cut_times[-1] < min_scene_length and len(cut_times) > 1:
        cut_times.pop()
    cut_times.append(window_end)

    scenes: list[dict[str, Any]] = []
    for index in range(len(cut_times) - 1):
        scenes.append(_scene(index, cut_times[index], cut_times[index + 1], "histogram"))
    return scenes


def refine_cut_times(
    video_path: Path,
    cut_times: list[float],
    fps: float,
    sample_fps: float,
    threshold: float,
    resize_width: int,
    min_scene_length: float,
) -> list[float]:
    if len(cut_times) < 2 or fps <= 1:
        return cut_times
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return cut_times
    span = max(1.0 / max(sample_fps, 1.0), 1.0 / fps) + (2.0 / fps)
    refined = [float(cut_times[0])]
    try:
        for cut in cut_times[1:]:
            search_start = max(refined[-1] + min_scene_length * 0.5, float(cut) - span)
            found = _first_change_time(
                capture,
                fps,
                search_start,
                float(cut),
                threshold,
                resize_width,
            )
            refined.append(found if found is not None else float(cut))
    finally:
        capture.release()
    return refined


def refine_scene_bounds(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if not scenes:
        return scenes
    settings = config.get("scene_detection", {})
    info = probe_media(video_path)
    fps = float(info.get("fps") or 24.0)
    cuts = [float(scenes[0]["start_time"])]
    cuts.extend(float(scene["end_time"]) for scene in scenes)
    refined = refine_cut_times(
        video_path,
        cuts,
        fps=fps,
        sample_fps=float(settings.get("sample_fps", 6)),
        threshold=float(settings.get("threshold", 0.35)),
        resize_width=int(settings.get("resize_width", 160)),
        min_scene_length=float(settings.get("min_scene_length", 1.2)),
    )
    updated = []
    for index, scene in enumerate(scenes):
        item = dict(scene)
        start = refined[index]
        end = refined[index + 1]
        item["start_time"] = round(start, 3)
        item["end_time"] = round(end, 3)
        item["duration"] = round(max(0.0, end - start), 3)
        updated.append(item)
    return updated


def _first_change_time(
    capture: cv2.VideoCapture,
    fps: float,
    start_time: float,
    end_time: float,
    threshold: float,
    resize_width: int,
) -> Optional[float]:
    start_frame = max(0, int(round(start_time * fps)))
    end_frame = max(start_frame + 1, int(round(end_time * fps)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    anchor_hist = None
    anchor_gray = None
    frame_index = start_frame
    while frame_index <= end_frame:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        height, width = frame.shape[:2]
        scale = resize_width / max(width, 1)
        resized = cv2.resize(frame, (resize_width, max(1, int(height * scale))))
        hist = _histogram(resized)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        if anchor_hist is None or anchor_gray is None:
            anchor_hist = hist
            anchor_gray = gray
            frame_index += 1
            continue
        hist_distance = float(cv2.compareHist(anchor_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        frame_delta = float(np.mean(cv2.absdiff(anchor_gray, gray))) / 255.0
        if hist_distance >= threshold or frame_delta >= 0.18:
            return frame_index / fps
        frame_index += 1
    return None


def _scene(index: int, start: float, end: float, method: str) -> dict[str, Any]:
    return {
        "id": index,
        "start_time": round(start, 3),
        "end_time": round(end, 3),
        "duration": round(end - start, 3),
        "scene_method": method,
    }
