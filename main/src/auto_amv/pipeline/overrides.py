from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

SPEED_MIN = 0.85
SPEED_MAX = 1.10
MIN_SCENE_SEC = 0.4


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_scene_overrides(work_dir: Path) -> list[dict[str, Any]]:
    payload = load_json(work_dir / "scene_overrides.json")
    if not isinstance(payload, dict):
        return []
    items = []
    for item in payload.get("scenes") or []:
        if not isinstance(item, dict):
            continue
        if item.get("video_id") is None or item.get("scene_id") is None:
            continue
        cleaned = {
            "video_id": str(item["video_id"]),
            "scene_id": int(item["scene_id"]),
            "start_time": float(item.get("start_time") or 0.0),
            "end_time": float(item.get("end_time") or 0.0),
        }
        for field in ("status", "parts", "note"):
            if field in item:
                cleaned[field] = deepcopy(item[field])
        items.append(cleaned)
    return items


def load_beat_overrides(work_dir: Path) -> dict[str, Any]:
    payload = load_json(work_dir / "beat_overrides.json")
    if not isinstance(payload, dict):
        return {"auto_beat_times": [], "manual_beat_times": [], "removed_beat_times": [], "beat_times": []}
    return {
        "auto_beat_times": [round(float(item), 3) for item in payload.get("auto_beat_times") or []],
        "manual_beat_times": [round(float(item), 3) for item in payload.get("manual_beat_times") or []],
        "removed_beat_times": [round(float(item), 3) for item in payload.get("removed_beat_times") or []],
        "beat_times": [round(float(item), 3) for item in payload.get("beat_times") or []],
    }


ALLOWED_SECTION_LABELS = {"intro", "verse", "chorus", "bridge", "inst", "outro"}


class LyricOverrides(list):
    """An explicitly saved subtitle list, which may be empty."""


def load_lyric_overrides(work_dir: Path) -> list[dict[str, Any]]:
    payload = load_json(work_dir / "lyric_overrides.json")
    if not isinstance(payload, dict):
        return []
    items: list[dict[str, Any]] = LyricOverrides() if payload.get("replace") else []
    for item in payload.get("lyrics") or []:
        if not isinstance(item, dict):
            continue
        from auto_amv.pipeline.lyrics import lyric_position

        saved = {
            "start": round(float(item.get("start") or 0.0), 3),
            "end": round(float(item.get("end") or 0.0), 3),
            "text": str(item.get("text") or ""),
        }
        saved.update(lyric_position(item))
        from auto_amv.pipeline.lyric_data import metadata

        saved.update(metadata(item))
        items.append(saved)
    return items


def apply_lyric_overrides(lyrics: list[dict[str, Any]], overrides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    replace = isinstance(overrides, LyricOverrides)
    if not overrides and not replace:
        return lyrics
    from auto_amv.pipeline.lyrics import lyric_position
    from auto_amv.pipeline.lyric_data import metadata, retime_words

    result = []
    for index, item in enumerate(overrides):
        base = lyrics[index] if index < len(lyrics) and isinstance(lyrics[index], dict) else {}
        if replace:
            base = {}
        start = round(float(item.get("start") or 0.0), 3)
        end = round(float(item.get("end") or 0.0), 3)
        text = str(item.get("text") or (base.get("text") if base else "") or "")
        merged = {
            **base,
            "start": start,
            "end": end,
            "text": text,
        }
        if base.get("words"):
            if str(base.get("text") or "") == text:
                merged["words"] = retime_words(base, start, end)
            else:
                merged.pop("words", None)
        merged.update(metadata(item))
        merged.pop("x", None)
        merged.pop("y", None)
        merged.update(lyric_position(item))
        result.append(merged)
    return result


def load_section_overrides(work_dir: Path) -> list[dict[str, Any]]:
    payload = load_json(work_dir / "section_overrides.json")
    if not isinstance(payload, dict):
        return []
    items = []
    for item in payload.get("sections") or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "verse")
        if label not in ALLOWED_SECTION_LABELS:
            label = "verse"
        items.append(
            {
                "start": round(float(item.get("start") or 0.0), 3),
                "end": round(float(item.get("end") or 0.0), 3),
                "label": label,
            }
        )
    return items


def apply_scene_overrides(videos: list[dict[str, Any]], overrides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(item["video_id"], int(item["scene_id"])): item for item in overrides}
    updated = deepcopy(videos)
    for video in updated:
        video_id = str(video.get("id") or "")
        for scene in video.get("scenes") or []:
            item = lookup.get((video_id, int(scene.get("id") or 0)))
            if not item:
                continue
            original_start = float(scene.get("start_time") or 0.0)
            original_end = float(scene.get("end_time") or original_start)
            start = max(original_start, float(item["start_time"]))
            end = min(original_end, float(item["end_time"]))
            if "status" in item:
                scene["material_status"] = item["status"]
            if "parts" in item:
                scene["material_parts"] = deepcopy(item["parts"])
            if end - start < MIN_SCENE_SEC:
                continue
            scene["start_time"] = round(start, 3)
            scene["end_time"] = round(end, 3)
            scene["duration"] = round(end - start, 3)
    for video in updated:
        for scene in video.get("scenes") or []:
            detected = scene.get("detected_parts")
            if not detected:
                continue
            base = scene.get("material_parts") or [
                {"start_time": float(scene["start_time"]), "end_time": float(scene["end_time"])}
            ]
            parts = []
            for left in base:
                for right in detected:
                    start = max(float(left["start_time"]), float(right["start_time"]), float(scene["start_time"]))
                    end = min(float(left["end_time"]), float(right["end_time"]), float(scene["end_time"]))
                    if end - start >= 0.2:
                        parts.append({"start_time": round(start, 3), "end_time": round(end, 3)})
            if parts:
                scene["material_parts"] = parts
            else:
                scene["material_status"] = "excluded"
    return updated


def apply_beat_overrides(rhythm: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    beats = [round(float(item), 3) for item in overrides.get("beat_times") or []]
    removed = [round(float(item), 3) for item in overrides.get("removed_beat_times") or []]
    manual = [round(float(item), 3) for item in overrides.get("manual_beat_times") or []]
    if not beats and not removed and not manual:
        return rhythm
    updated = dict(rhythm)
    if not updated.get("auto_beat_times"):
        updated["auto_beat_times"] = list(updated.get("beat_times") or [])
    if beats:
        updated["beat_times"] = sorted(set(beats))
    elif removed:
        current = [round(float(item), 3) for item in updated.get("beat_times") or []]
        updated["beat_times"] = [item for item in current if all(abs(item - gone) > 0.04 for gone in removed)]
        updated["beat_times"] = sorted(set(updated["beat_times"] + manual))
    updated["manual_beat_times"] = manual
    updated["removed_beat_times"] = removed
    return updated


def apply_section_overrides(rhythm: dict[str, Any], sections: list[dict[str, Any]]) -> dict[str, Any]:
    if not sections:
        return rhythm
    updated = dict(rhythm)
    updated["sections"] = [
        {
            "start": round(float(item.get("start") or 0.0), 3),
            "end": round(float(item.get("end") or 0.0), 3),
            "label": str(item.get("label") or "verse"),
        }
        for item in sections
    ]
    return updated


def apply_job_overrides(
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    work_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    updated = apply_beat_overrides(rhythm, load_beat_overrides(work_dir))
    updated = apply_section_overrides(updated, load_section_overrides(work_dir))
    return apply_scene_overrides(videos, load_scene_overrides(work_dir)), updated


def scene_catalog(videos: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    catalog: dict[tuple[str, int], dict[str, Any]] = {}
    for video in videos:
        video_id = str(video.get("id") or "")
        for scene in video.get("scenes") or []:
            start = float(scene.get("start_time") or 0.0)
            end = float(scene.get("end_time") or start)
            catalog[(video_id, int(scene.get("id") or 0))] = {
                "start_time": start,
                "end_time": end,
                "duration": float(scene.get("duration") or (end - start)),
            }
    return catalog


def handle_seconds(clips: list[dict[str, Any]], index: int, config: Optional[dict[str, Any]] = None) -> tuple[float, float]:
    render = (config or {}).get("render") or {}
    dissolve_sec = float(render.get("crossfade_sec", 0.5))
    handle_limit = float(render.get("crossfade_handle_sec", 3.0))
    fade = min(max(dissolve_sec, 0.2), handle_limit)
    head = 0.0
    tail = 0.0
    if index > 0 and str(clips[index].get("transition") or "cut") == "dissolve":
        head = fade / 2
    if index + 1 < len(clips) and str(clips[index + 1].get("transition") or "cut") == "dissolve":
        tail = fade / 2
    return head, tail


def fit_clip_speed(
    clip: dict[str, Any],
    clips: list[dict[str, Any]],
    index: int,
    scene: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
    prefer_window: bool = False,
) -> dict[str, Any]:
    updated = dict(clip)
    timeline = float(updated["timeline_end"]) - float(updated["timeline_start"])
    if timeline <= 0:
        raise ValueError("clip timeline is invalid")
    head, tail = handle_seconds(clips, index, config)
    needed = timeline + head + tail
    scene_start = float(scene["start_time"])
    scene_end = float(scene["end_time"])
    source_start = float(updated.get("source_start") or scene_start)
    source_duration = float(updated.get("source_duration") or timeline)
    source_end = source_start + source_duration

    if head > 0 and source_start - scene_start + 1e-6 < head:
        source_start = min(scene_end - MIN_SCENE_SEC, scene_start + head)
    source_start = min(max(source_start, scene_start), max(scene_start, scene_end - MIN_SCENE_SEC))
    available_end = scene_end - tail
    if prefer_window:
        available_end = min(available_end, max(source_end, source_start + MIN_SCENE_SEC))
    available = max(0.0, available_end - source_start)
    if available <= 0:
        raise ValueError("clip source is outside the selected scene")

    if not prefer_window and available + 0.04 >= timeline:
        take = min(available, timeline)
        if available + 0.04 >= needed:
            take = timeline
        updated["source_start"] = round(source_start, 3)
        updated["source_duration"] = round(take, 3)
        updated["playback_rate"] = 1.0 if abs(take - timeline) <= 0.04 else round(take / timeline, 4)
        if SPEED_MIN - 0.001 <= float(updated["playback_rate"]) <= SPEED_MAX + 0.001:
            return updated

    ratio = available / timeline
    if ratio + 1e-6 < SPEED_MIN or ratio - 1e-6 > SPEED_MAX:
        if available + 0.04 >= timeline and ratio <= SPEED_MAX + 0.001:
            take = timeline
            updated["source_start"] = round(source_start, 3)
            updated["source_duration"] = round(take, 3)
            updated["playback_rate"] = 1.0
            return updated
        raise ValueError("source length is outside the speed range")
    updated["source_start"] = round(source_start, 3)
    updated["source_duration"] = round(available, 3)
    updated["playback_rate"] = round(available / timeline, 4)
    return updated


class ClipFitError(ValueError):
    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__(str(errors[0]["message"]))
        self.errors = errors


def fit_plan_speeds(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    config: Optional[dict[str, Any]] = None,
    prefer_indexes: Optional[set[int]] = None,
) -> dict[str, Any]:
    catalog = scene_catalog(videos)
    clips = [dict(item) for item in plan.get("clips") or []]
    fitted = []
    preferred = prefer_indexes or set()
    errors: list[dict[str, Any]] = []
    for index, clip in enumerate(clips):
        key = (str(clip.get("video_id")), int(clip.get("scene_id") or 0))
        scene = catalog.get(key)
        try:
            if scene is None:
                raise ValueError("clip refers to an unknown scene")
            fitted.append(
                fit_clip_speed(
                    clip,
                    clips,
                    index,
                    scene,
                    config=config,
                    prefer_window=index in preferred,
                )
            )
        except ValueError as exc:
            errors.append({"index": index, "clip": clip, "message": str(exc)})
    if errors:
        raise ClipFitError(errors)
    updated = dict(plan)
    updated["clips"] = fitted
    return updated
