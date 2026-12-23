from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "label": "均衡",
        "beats_per_cut": 0,
        "min_clip_length": 0.8,
        "max_clip_length": 8.0,
        "hold_min_sec": 3.0,
        "hold_target_sec": 4.0,
        "hold_max_sec": 5.0,
        "insert_beats": 2,
        "insert_group": 3,
        "insert_mode": "chorus",
        "reuse_penalty": 0.35,
        "visual_weight": 0.45,
        "character_weight": 0.12,
    },
    "fast": {
        "label": "快切",
        "beats_per_cut": 0,
        "min_clip_length": 0.8,
        "max_clip_length": 8.0,
        "hold_min_sec": 3.0,
        "hold_target_sec": 3.4,
        "hold_max_sec": 5.0,
        "insert_beats": 2,
        "insert_group": 4,
        "insert_mode": "energy",
        "reuse_penalty": 0.5,
        "visual_weight": 0.35,
        "character_weight": 0.08,
    },
    "dense": {
        "label": "密剪",
        "beats_per_cut": 0,
        "min_clip_length": 0.8,
        "max_clip_length": 8.0,
        "hold_min_sec": 3.0,
        "hold_target_sec": 3.2,
        "hold_max_sec": 4.6,
        "insert_beats": 2,
        "insert_group": 4,
        "insert_mode": "energy",
        "reuse_penalty": 0.45,
        "visual_weight": 0.38,
        "character_weight": 0.08,
    },
    "lyrical": {
        "label": "抒情",
        "beats_per_cut": 0,
        "min_clip_length": 0.8,
        "max_clip_length": 8.0,
        "hold_min_sec": 4.0,
        "hold_target_sec": 6.0,
        "hold_max_sec": 8.0,
        "insert_beats": 2,
        "insert_group": 2,
        "insert_mode": "rare",
        "reuse_penalty": 0.25,
        "visual_weight": 0.55,
        "character_weight": 0.1,
    },
    "character": {
        "label": "角色向",
        "beats_per_cut": 0,
        "min_clip_length": 0.8,
        "max_clip_length": 8.0,
        "hold_min_sec": 3.0,
        "hold_target_sec": 4.2,
        "hold_max_sec": 5.5,
        "insert_beats": 2,
        "insert_group": 3,
        "insert_mode": "chorus",
        "reuse_penalty": 0.4,
        "visual_weight": 0.35,
        "character_weight": 0.55,
    },
}


def normalize_style(style: Optional[str]) -> str:
    value = (style or "balanced").strip().lower()
    if value not in STYLE_PRESETS:
        raise ValueError("不支援的剪輯風格")
    return value


def apply_style(
    config: dict[str, Any],
    style: Optional[str],
    beats_per_cut: Optional[int] = None,
) -> dict[str, Any]:
    merged = deepcopy(config)
    preset = STYLE_PRESETS[normalize_style(style)]
    merged.setdefault("rhythm", {})
    merged.setdefault("editing", {})
    merged["editing"]["style"] = normalize_style(style)
    merged["editing"]["min_clip_length"] = preset["min_clip_length"]
    merged["editing"]["max_clip_length"] = preset["max_clip_length"]
    merged["editing"]["hold_min_sec"] = preset["hold_min_sec"]
    merged["editing"]["hold_target_sec"] = preset["hold_target_sec"]
    merged["editing"]["hold_max_sec"] = preset["hold_max_sec"]
    merged["editing"]["insert_beats"] = preset["insert_beats"]
    merged["editing"]["insert_group"] = preset["insert_group"]
    merged["editing"]["insert_mode"] = preset["insert_mode"]
    merged["editing"]["reuse_penalty"] = preset["reuse_penalty"]
    merged["editing"]["visual_weight"] = preset["visual_weight"]
    merged["editing"]["character_weight"] = preset["character_weight"]
    merged["rhythm"]["beats_per_cut"] = int(preset["beats_per_cut"] if beats_per_cut is None else beats_per_cut)
    return merged


def refine_style_from_song(config: dict[str, Any], rhythm: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(config)
    editing = merged.setdefault("editing", {})
    rhythm_cfg = merged.setdefault("rhythm", {})
    bpm = float(rhythm.get("bpm") or 0.0)
    duration = float(rhythm.get("duration") or 0.0) or 1.0
    sections = rhythm.get("sections") or []
    chorus = 0.0
    for section in sections:
        if str(section.get("label") or "") == "chorus":
            chorus += max(0.0, float(section.get("end") or 0.0) - float(section.get("start") or 0.0))
    chorus_ratio = chorus / duration
    interval = 60.0 / bpm if bpm > 1 else 0.0
    rhythm_cfg["edit_pace"] = {
        "bpm": round(bpm, 3),
        "beat_interval": round(interval, 4) if interval else None,
        "two_beats_sec": round(interval * 2, 3) if interval else None,
        "five_beats_sec": round(interval * 5, 3) if interval else None,
        "eight_beats_sec": round(interval * 8, 3) if interval else None,
        "chorus_ratio": round(chorus_ratio, 3),
    }
    if int(rhythm_cfg.get("beats_per_cut") or 0) > 0 or bool(editing.get("holds_locked")):
        return merged
    style = str(editing.get("style") or "balanced")
    if style == "balanced":
        if bpm >= 128 and chorus_ratio >= 0.28:
            editing["insert_mode"] = "energy"
            editing["hold_target_sec"] = 3.4
            editing["insert_group"] = 4
        elif 1 < bpm <= 96:
            editing["hold_target_sec"] = 4.5
            editing["hold_max_sec"] = 5.5
    return merged
