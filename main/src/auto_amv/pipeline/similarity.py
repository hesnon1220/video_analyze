from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

THUMB_SIZE = (16, 9)
HIST_BINS = 32


def signature_from_frame(frame: np.ndarray) -> dict[str, Any]:
    thumb = cv2.resize(frame, THUMB_SIZE)
    gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [HIST_BINS], [0, 256]).astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(hist))
    if norm > 0:
        hist = hist / norm
    return {
        "thumb": [int(value) for value in thumb.reshape(-1)],
        "hist": [round(float(value), 5) for value in hist],
        "mean": round(float(np.mean(gray)), 3),
        "dark": round(float(np.mean(gray < 24)), 4),
        "bright": round(float(np.mean(gray > 230)), 4),
    }


def frame_stats(frame: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
    return {
        "mean": float(np.mean(gray)),
        "dark": float(np.mean(gray < 24)),
        "bright": float(np.mean(gray > 230)),
    }


def is_interstitial_frame(frame: np.ndarray) -> bool:
    stats = frame_stats(frame)
    if stats["dark"] >= 0.98 and stats["bright"] <= 0.01 and stats["mean"] < 12.0:
        return True
    if stats["dark"] >= 0.85 and stats["bright"] >= 0.04 and stats["mean"] < 45.0:
        return True
    return False


def scene_is_interstitial(frames: list[np.ndarray]) -> bool:
    if not frames:
        return False
    hits = sum(1 for frame in frames if is_interstitial_frame(frame))
    return hits >= max(1, (len(frames) + 1) // 2)


def representative_frame(frames: list[np.ndarray]) -> Optional[np.ndarray]:
    if not frames:
        return None
    usable = [frame for frame in frames if not is_interstitial_frame(frame)]
    pool = usable or frames
    return pool[len(pool) // 2]


def scenes_are_duplicate(
    left: dict[str, Any],
    right: dict[str, Any],
    left_video_id: str = "",
    right_video_id: str = "",
    config: Optional[dict[str, Any]] = None,
) -> bool:
    left_sig = left.get("signature")
    right_sig = right.get("signature")
    if not isinstance(left_sig, dict) or not isinstance(right_sig, dict):
        return False
    editing = (config or {}).get("editing") or {}
    color_limit = float(editing.get("duplicate_color", 0.88))
    same_color = float(editing.get("duplicate_same_color", 0.72))
    same_hist = float(editing.get("duplicate_same_hist", 0.985))
    near_color = float(editing.get("duplicate_near_color", 0.60))
    near_hist = float(editing.get("duplicate_near_hist", 0.96))

    color = _thumb_correlation(left_sig.get("thumb"), right_sig.get("thumb"))
    hist = _hist_similarity(left_sig.get("hist"), right_sig.get("hist"))
    if color is None or hist is None:
        return False
    if color >= color_limit:
        return True

    same_video = bool(left_video_id) and left_video_id == right_video_id
    if not same_video:
        return False
    if color >= same_color and hist >= same_hist:
        return True
    gap = abs(int(left.get("id") or 0) - int(right.get("id") or 0))
    return gap <= 2 and color >= near_color and hist >= near_hist


def drop_interstitial_scenes(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [scene for scene in scenes if not scene.get("interstitial")]


def assign_scene_groups(
    scenes: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    editing = (config or {}).get("editing") or {}
    hist_limit = float(editing.get("scene_group_hist", 0.96))
    color_limit = float(editing.get("scene_group_color", 0.70))
    gap_limit = float(editing.get("scene_group_gap_sec", 0.45))
    ordered = sorted(scenes, key=lambda item: float(item.get("start_time") or 0.0))
    group_id = 0
    previous = None
    grouped = []
    for scene in ordered:
        item = dict(scene)
        if previous is None:
            item["scene_group"] = group_id
        else:
            previous_end = previous.get("detected_end_time")
            if previous_end is None:
                previous_end = previous.get("end_time") or 0.0
            gap = float(item.get("start_time") or 0.0) - float(previous_end)
            if gap <= gap_limit and _same_scene_group(previous, item, hist_limit, color_limit):
                item["scene_group"] = int(previous.get("scene_group") or group_id)
            else:
                group_id += 1
                item["scene_group"] = group_id
        grouped.append(item)
        previous = item
    by_id = {int(item["id"]): item for item in grouped}
    return [by_id.get(int(scene["id"]), scene) for scene in scenes]


def _same_scene_group(
    left: dict[str, Any],
    right: dict[str, Any],
    hist_limit: float,
    color_limit: float,
) -> bool:
    left_sig = left.get("signature")
    right_sig = right.get("signature")
    if not isinstance(left_sig, dict) or not isinstance(right_sig, dict):
        return False
    color = _thumb_correlation(left_sig.get("thumb"), right_sig.get("thumb"))
    hist = _hist_similarity(left_sig.get("hist"), right_sig.get("hist"))
    if color is None or hist is None:
        return False
    return hist >= hist_limit and color >= color_limit


def _thumb_correlation(left: Any, right: Any) -> Optional[float]:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return None
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    if float(np.std(a)) < 1e-3 or float(np.std(b)) < 1e-3:
        return 1.0 if float(np.mean(np.abs(a - b))) < 4.0 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _hist_similarity(left: Any, right: Any) -> Optional[float]:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return None
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)
