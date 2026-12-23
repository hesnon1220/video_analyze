from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "label": "均衡",
        "beats_per_cut": 4,
        "min_clip_length": 1.0,
        "max_clip_length": 4.0,
        "reuse_penalty": 0.35,
        "visual_weight": 0.45,
        "character_weight": 0.12,
    },
    "fast": {
        "label": "快切",
        "beats_per_cut": 2,
        "min_clip_length": 0.6,
        "max_clip_length": 2.0,
        "reuse_penalty": 0.5,
        "visual_weight": 0.35,
        "character_weight": 0.08,
    },
    "dense": {
        "label": "密剪",
        "beats_per_cut": 2,
        "min_clip_length": 0.45,
        "max_clip_length": 1.6,
        "reuse_penalty": 0.45,
        "visual_weight": 0.38,
        "character_weight": 0.08,
    },
    "lyrical": {
        "label": "抒情",
        "beats_per_cut": 8,
        "min_clip_length": 2.0,
        "max_clip_length": 6.0,
        "reuse_penalty": 0.25,
        "visual_weight": 0.55,
        "character_weight": 0.1,
    },
    "character": {
        "label": "角色向",
        "beats_per_cut": 4,
        "min_clip_length": 1.2,
        "max_clip_length": 4.5,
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
    merged["editing"]["reuse_penalty"] = preset["reuse_penalty"]
    merged["editing"]["visual_weight"] = preset["visual_weight"]
    merged["editing"]["character_weight"] = preset["character_weight"]
    merged["rhythm"]["beats_per_cut"] = int(beats_per_cut or preset["beats_per_cut"])
    return merged
