from __future__ import annotations

from typing import Any, Optional

import numpy as np

SHOT_SCALES = ("close", "medium", "wide", "unknown")
MOODS = ("dark", "vivid", "tense", "calm", "neutral")


def attach_scene_vectors(
    scenes: list[dict[str, Any]],
    episode_index: int,
    episode_count: int,
    window: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    attached = []
    for scene in scenes:
        item = dict(scene)
        item["vector"] = build_scene_vector(item, episode_index, episode_count, window)
        attached.append(item)
    return attached


def build_scene_vector(
    scene: dict[str, Any],
    episode_index: int = 0,
    episode_count: int = 1,
    window: Optional[dict[str, Any]] = None,
) -> list[float]:
    signature = scene.get("signature") if isinstance(scene.get("signature"), dict) else {}
    hist = [float(value) for value in (signature.get("hist") or [])][:32]
    if len(hist) < 32:
        hist.extend([0.0] * (32 - len(hist)))
    features = scene.get("features") if isinstance(scene.get("features"), dict) else {}
    window = window or {}
    start = float(window.get("start") or 0.0)
    end = float(window.get("end") or scene.get("end_time") or start + 1.0)
    span = max(end - start, 1e-3)
    position = (float(scene.get("start_time") or start) - start) / span
    episode = episode_index / float(max(episode_count - 1, 1))
    values = [
        *hist,
        float(features.get("brightness") or signature.get("mean") or 0.0) / 255.0,
        float(scene.get("motion") or 0.0),
        float(scene.get("text_score") or 0.0),
        1.0 if scene.get("static") else 0.0,
        max(0.0, min(position, 1.0)),
        max(0.0, min(episode, 1.0)),
        *_one_hot(str(scene.get("shot_scale") or "unknown"), SHOT_SCALES),
        *_one_hot(str(scene.get("mood") or "neutral"), MOODS),
    ]
    vector = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return [round(float(value), 5) for value in vector.tolist()]


def cosine_similarity(left: Any, right: Any) -> Optional[float]:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right) or not left:
        return None
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return None
    return float(np.dot(a, b) / denom)


def _one_hot(value: str, labels: tuple[str, ...]) -> list[float]:
    return [1.0 if value == label else 0.0 for label in labels]
