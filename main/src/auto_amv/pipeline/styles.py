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
    interval = _beat_interval(rhythm, bpm)
    insert_beats = _insert_beats_for_interval(interval) if interval else int(editing.get("insert_beats") or 2)
    rhythm_cfg["edit_pace"] = {
        "bpm": round(bpm, 3),
        "beat_interval": round(interval, 4) if interval else None,
        "two_beats_sec": round(interval * 2, 3) if interval else None,
        "five_beats_sec": round(interval * 5, 3) if interval else None,
        "eight_beats_sec": round(interval * 8, 3) if interval else None,
        "chorus_ratio": round(chorus_ratio, 3),
        "insert_beats": insert_beats,
    }
    if interval <= 0:
        return merged

    manual_beats = int(rhythm_cfg.get("beats_per_cut") or 0)
    style = str(editing.get("style") or "balanced")
    locked = bool(editing.get("holds_locked"))
    if manual_beats > 0:
        editing["insert_beats"] = insert_beats
        editing["hold_beats"] = manual_beats
        rhythm_cfg["edit_pace"]["hold_beats"] = manual_beats
        rhythm_cfg["edit_pace"]["hold_target_sec"] = round(manual_beats * interval, 3)
        return merged

    if not locked:
        preset = STYLE_PRESETS.get(style) or STYLE_PRESETS["balanced"]
        editing["hold_min_sec"] = float(preset["hold_min_sec"])
        editing["hold_target_sec"] = float(preset["hold_target_sec"])
        editing["hold_max_sec"] = float(preset["hold_max_sec"])
        editing["insert_group"] = int(preset["insert_group"])
        editing["insert_mode"] = str(preset["insert_mode"])
        if style == "balanced":
            if bpm >= 128 and chorus_ratio >= 0.28:
                editing["insert_mode"] = "energy"
                editing["hold_target_sec"] = 3.4
                editing["insert_group"] = 4
            elif 1 < bpm <= 96:
                editing["hold_target_sec"] = 4.5
                editing["hold_max_sec"] = 5.5
        elif style in {"fast", "dense"} and bpm >= 120:
            editing["insert_mode"] = "energy"
        elif style == "lyrical" and bpm >= 128 and chorus_ratio >= 0.35:
            editing["insert_mode"] = "chorus"

    hold_min = float(editing.get("hold_min_sec") or 3.0)
    hold_target = float(editing.get("hold_target_sec") or 4.0)
    hold_max = float(editing.get("hold_max_sec") or 5.0)
    max_clip = float(editing.get("max_clip_length") or 8.0)
    hold_max = min(max(hold_max, hold_min), max(max_clip, hold_min))
    hold_target = min(max(hold_target, hold_min), hold_max)
    min_beats = _beats_for_span(hold_min, interval, hold_min, hold_max)
    target_beats = _beats_for_span(hold_target, interval, hold_min, hold_max)
    max_beats = max(target_beats, _beats_for_span(hold_max, interval, hold_min, hold_max))
    if style == "lyrical" and not locked:
        min_beats = max(min_beats, 6 if 6 * interval <= hold_max + 1e-6 else min_beats)
        target_beats = max(target_beats, min_beats)
        max_beats = max(max_beats, target_beats)
    target_beats = min(max(target_beats, min_beats), max_beats)
    editing["hold_min_beats"] = min_beats
    editing["hold_beats"] = target_beats
    editing["hold_max_beats"] = max_beats
    editing["hold_min_sec"] = round(min_beats * interval, 3)
    editing["hold_target_sec"] = round(target_beats * interval, 3)
    editing["hold_max_sec"] = round(max_beats * interval, 3)
    editing["insert_beats"] = insert_beats
    rhythm_cfg["edit_pace"]["hold_beats"] = target_beats
    rhythm_cfg["edit_pace"]["hold_min_beats"] = min_beats
    rhythm_cfg["edit_pace"]["hold_max_beats"] = max_beats
    rhythm_cfg["edit_pace"]["hold_target_sec"] = editing["hold_target_sec"]
    rhythm_cfg["edit_pace"]["insert_beats"] = insert_beats
    return merged


def _beat_interval(rhythm: dict[str, Any], bpm: float) -> float:
    beats = [float(item) for item in rhythm.get("beat_times") or [] if float(item) >= 0]
    gaps = [beats[index] - beats[index - 1] for index in range(1, len(beats))]
    gaps = [gap for gap in gaps if gap > 0.05]
    if gaps:
        gaps.sort()
        return gaps[len(gaps) // 2]
    if bpm > 1:
        return 60.0 / bpm
    return 0.0


def _beats_for_span(target: float, interval: float, minimum: float, maximum: float) -> int:
    interval = max(interval, 0.05)
    beats = max(1, int(round(target / interval)))
    while beats > 1 and beats * interval > maximum + 1e-6:
        beats -= 1
    while (beats + 1) * interval <= maximum + 1e-6 and beats * interval + 1e-6 < minimum:
        beats += 1
    return max(1, beats)


def _insert_beats_for_interval(interval: float) -> int:
    if interval <= 0:
        return 2
    best = 2
    best_error = abs(2 * interval - 1.0)
    for beats in (1, 2, 3, 4):
        span = beats * interval
        if span + 1e-6 < 0.85 or span - 1e-6 > 1.35:
            continue
        error = abs(span - 1.0)
        if error + 1e-9 < best_error:
            best = beats
            best_error = error
    if 2 * interval > 1.35:
        return 2
    return best
