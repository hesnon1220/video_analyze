from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def detect_sections(rhythm: dict[str, Any], config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    duration = float(rhythm.get("duration") or 0.0)
    runtime = (config or {}).get("runtime") or {}
    if runtime.get("enable_songformer"):
        modeled = _songformer_sections(rhythm)
        if modeled:
            return {"sections": modeled, "structure_source": "songformer"}
    sections = _heuristic_sections(rhythm, duration)
    downbeats = [float(t) for t in rhythm.get("downbeat_times") or []]
    if len(downbeats) >= 4:
        return {"sections": snap_to_downbeats(sections, downbeats), "structure_source": "heuristic+downbeats"}
    return {
        "sections": sections,
        "structure_source": "heuristic",
    }


def snap_to_downbeats(sections: list[dict[str, Any]], downbeats: list[float]) -> list[dict[str, Any]]:
    """Move inner boundaries to the nearest bar line when one is close enough."""
    gaps = sorted(b - a for a, b in zip(downbeats, downbeats[1:]))
    reach = min(2.5, gaps[len(gaps) // 2] * 0.75)
    result = [dict(item) for item in sections]
    for left, right in zip(result, result[1:]):
        edge = float(left["end"])
        nearest = min(downbeats, key=lambda t: abs(t - edge))
        if abs(nearest - edge) <= reach and nearest - float(left["start"]) >= 1.0 \
                and float(right["end"]) - nearest >= 1.0:
            left["end"] = right["start"] = round(nearest, 3)
    return result


def section_at(sections: list[dict[str, Any]], timestamp: float) -> Optional[dict[str, Any]]:
    for item in sections:
        if float(item.get("start") or 0.0) <= timestamp < float(item.get("end") or 0.0):
            return item
    return sections[-1] if sections else None


def _songformer_sections(rhythm: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        import songformer  # type: ignore  # pragma: no cover - optional dependency
    except Exception as exc:  # pragma: no cover
        logger.warning("SongFormer unavailable, fallback to heuristic sections: %s", exc)
        return []
    logger.warning("SongFormer adapter is reserved, fallback to heuristic sections")
    return []


def _heuristic_sections(rhythm: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    if duration <= 0:
        return []
    energy = rhythm.get("energy_curve") or []
    vocal = rhythm.get("vocal_activity") or []
    if len(energy) < 4:
        return [_section(0.0, duration, "verse", 0.5, 0.0)]

    step = 4.0 if duration >= 60 else 2.0
    windows: list[dict[str, float]] = []
    cursor = 0.0
    while cursor < duration:
        end = min(duration, cursor + step)
        windows.append(
            {
                "start": cursor,
                "end": end,
                "energy": _curve_mean(energy, cursor, end),
                "vocal": _curve_mean(vocal, cursor, end) if vocal else 0.0,
            }
        )
        cursor = end

    energies = [item["energy"] for item in windows]
    vocals = [item["vocal"] for item in windows]
    energy_mid = _median(energies)
    energy_high = _percentile(energies, 0.7)
    vocal_mid = _median(vocals) if any(vocals) else 0.0

    labeled: list[dict[str, Any]] = []
    for index, window in enumerate(windows):
        label = _label_window(
            index=index,
            total=len(windows),
            duration=duration,
            energy=window["energy"],
            vocal=window["vocal"],
            energy_mid=energy_mid,
            energy_high=energy_high,
            vocal_mid=vocal_mid,
        )
        labeled.append(
            _section(window["start"], window["end"], label, window["energy"], window["vocal"])
        )
    return _merge_sections(_smooth_labels(labeled), duration)


def _smooth_labels(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(items) < 3:
        return items
    smoothed = [dict(item) for item in items]
    for index in range(1, len(items) - 1):
        previous_label = items[index - 1]["label"]
        current_label = items[index]["label"]
        next_label = items[index + 1]["label"]
        if previous_label == next_label and current_label != previous_label:
            smoothed[index]["label"] = previous_label
    return smoothed


def _label_window(
    index: int,
    total: int,
    duration: float,
    energy: float,
    vocal: float,
    energy_mid: float,
    energy_high: float,
    vocal_mid: float,
) -> str:
    start_ratio = index / max(total, 1)
    end_ratio = (index + 1) / max(total, 1)
    if duration >= 12 and start_ratio < 0.12 and vocal < max(vocal_mid, 0.18):
        return "intro"
    if duration >= 12 and end_ratio > 0.9 and vocal < max(vocal_mid, 0.18):
        return "outro"
    if vocal < max(vocal_mid * 0.7, 0.12) and energy < energy_mid:
        return "inst"
    if energy >= energy_high and vocal >= vocal_mid:
        return "chorus"
    if 0.45 <= start_ratio <= 0.7 and energy < energy_mid:
        return "bridge"
    return "verse"


def _merge_sections(items: list[dict[str, Any]], duration: float = 0.0) -> list[dict[str, Any]]:
    if not items:
        return []
    merged = [dict(items[0])]
    for item in items[1:]:
        current = merged[-1]
        if item["label"] == current["label"]:
            current["end"] = item["end"]
            current["energy"] = round((float(current["energy"]) + float(item["energy"])) / 2, 4)
            current["vocal"] = round((float(current["vocal"]) + float(item["vocal"])) / 2, 4)
        else:
            merged.append(dict(item))
    min_length = 8.0 if duration >= 60 else 2.0
    changed = True
    while changed and len(merged) >= 2:
        changed = False
        for index, item in enumerate(list(merged)):
            length = float(item["end"]) - float(item["start"])
            if length >= min_length:
                continue
            if index == 0:
                merged[1]["start"] = item["start"]
                merged.pop(0)
            elif index == len(merged) - 1:
                merged[-2]["end"] = item["end"]
                merged.pop()
            else:
                previous_length = float(merged[index - 1]["end"]) - float(merged[index - 1]["start"])
                next_length = float(merged[index + 1]["end"]) - float(merged[index + 1]["start"])
                if previous_length >= next_length:
                    merged[index - 1]["end"] = item["end"]
                else:
                    merged[index + 1]["start"] = item["start"]
                merged.pop(index)
            changed = True
            break
    collapsed = [dict(merged[0])]
    for item in merged[1:]:
        current = collapsed[-1]
        if item["label"] == current["label"]:
            current["end"] = item["end"]
        else:
            collapsed.append(dict(item))
    return collapsed


def _section(start: float, end: float, label: str, energy: float, vocal: float) -> dict[str, Any]:
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "label": label,
        "energy": round(float(energy), 4),
        "vocal": round(float(vocal), 4),
    }


def _curve_mean(curve: list[dict[str, Any]], start: float, end: float) -> float:
    values = [
        float(item.get("value") or 0.0)
        for item in curve
        if start <= float(item.get("time") or 0.0) < end
    ]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * ratio))))
    return ordered[index]
