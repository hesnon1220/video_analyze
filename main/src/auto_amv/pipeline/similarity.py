from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional

import cv2
import numpy as np

THUMB_SIZE = (16, 9)
HIST_BINS = 32
CACHE_LIMIT = 8192
# Closer than this to a limit, the original correlation decides.
EXACT_MARGIN = 1e-4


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
    color = _settle(color, left_sig, right_sig, (color_limit, same_color, near_color))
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
    color = _settle(color, left_sig, right_sig, (color_limit,))
    return hist >= hist_limit and color >= color_limit


class _Prepared:
    """Bounded cache of arrays derived from signature lists.

    Entries are found by identity and checked against a copy, so an edited list is recomputed.
    """

    def __init__(self, prepare: Callable[[list], tuple]):
        self.prepare = prepare
        self.entries: "OrderedDict[int, tuple[list, list, tuple]]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, values: list) -> tuple:
        key = id(values)
        entry = self.entries.get(key)
        if entry is not None and entry[0] is values and entry[1] == values:
            return entry[2]
        prepared = self.prepare(values)
        with self.lock:
            self.entries[key] = (values, list(values), prepared)
            self.entries.move_to_end(key)
            while len(self.entries) > CACHE_LIMIT:
                self.entries.popitem(last=False)
        return prepared


def _prepare_thumb(values: list) -> tuple:
    a = np.asarray(values, dtype=np.float32)
    if a.ndim != 1 or len(a) < 2:
        return a, None, None
    if float(np.std(a)) < 1e-3:
        return a, True, None
    centered = a.astype(np.float64)
    centered -= centered.mean()
    norm = math.sqrt(float(centered @ centered))
    if not math.isfinite(norm) or norm <= 0:
        return a, None, None
    return a, False, centered / norm


def _prepare_hist(values: list) -> tuple:
    a = np.asarray(values, dtype=np.float32)
    return a, np.linalg.norm(a)


_thumbs = _Prepared(_prepare_thumb)
_hists = _Prepared(_prepare_hist)


def _exact_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) < 1e-3 or float(np.std(b)) < 1e-3:
        return 1.0 if float(np.mean(np.abs(a - b))) < 4.0 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _settle(color: float, left_sig: dict[str, Any], right_sig: dict[str, Any], limits: tuple) -> float:
    for limit in limits:
        if abs(color - limit) < EXACT_MARGIN:
            return _exact_correlation(_thumbs.get(left_sig["thumb"])[0], _thumbs.get(right_sig["thumb"])[0])
    return color


def _thumb_correlation(left: Any, right: Any) -> Optional[float]:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return None
    a, a_flat, a_unit = _thumbs.get(left)
    b, b_flat, b_unit = _thumbs.get(right)
    if a_flat is None or b_flat is None:
        return _exact_correlation(a, b)
    if a_flat or b_flat:
        return 1.0 if float(np.mean(np.abs(a - b))) < 4.0 else 0.0
    return max(-1.0, min(1.0, float(np.dot(a_unit, b_unit))))


def _hist_similarity(left: Any, right: Any) -> Optional[float]:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return None
    a, a_norm = _hists.get(left)
    b, b_norm = _hists.get(right)
    denom = float(a_norm * b_norm)
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)
