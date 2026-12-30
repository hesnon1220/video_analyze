from __future__ import annotations

import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from auto_amv.core.project_io import read_json, write_json
from auto_amv.pipeline.edit_schema import validate_edit
from auto_amv.pipeline.overrides import (
    SPEED_MAX,
    SPEED_MIN,
    apply_scene_overrides,
    load_scene_overrides,
)
from auto_amv.pipeline.planner import (
    _choose_transition,
    _clear_start,
    _duplicate_penalty,
    _keyword_lyric_scale,
    _length_fit,
    _lyric_at,
    _lyric_scene_bonus,
    _NearDuplicates,
    _same_section,
    _section_scene_bonus,
    _semantic_index,
    _small_text_penalty,
    _stored_text,
    _subtitle_bands,
    _text_spans,
    build_beat_segments,
)
from auto_amv.pipeline.similarity import scenes_are_duplicate
from auto_amv.pipeline.structure import section_at

MIN_CUT = 0.8
EPS = 0.002


class EditConflict(ValueError):
    def __init__(self, message: str, conflicts: Optional[list[dict[str, Any]]] = None, status: int = 400):
        super().__init__(message)
        self.conflicts = conflicts or []
        self.status = status


def number(value: Any, label: str = "時間") -> float:
    if isinstance(value, bool) or value is None:
        raise EditConflict(f"{label}格式無效")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise EditConflict(f"{label}格式無效") from exc
    if not math.isfinite(result):
        raise EditConflict(f"{label}格式無效")
    return result


def integer(value: Any, label: str = "編號") -> int:
    result = number(value, label)
    if int(result) != result:
        raise EditConflict(f"{label}格式無效")
    return int(result)


def same(a: Any, b: Any) -> bool:
    return abs(float(a) - float(b)) <= EPS


def key_of(clip: dict[str, Any]) -> tuple[str, int]:
    return str(clip.get("video_id") or ""), int(clip.get("scene_id") or 0)


def new_segment(index: int, start: float, end: float, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"seg_{index:03d}",
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "origin": "auto",
        "locked": False,
        "preferred_video_id": None,
        "preferred_scene_id": None,
        "note": "",
        "purpose": "normal",
        **extra,
    }


def segments_from_plan(plan: dict[str, Any], duration: float = 0.0) -> list[dict[str, Any]]:
    clips = plan.get("clips") or []
    result = []
    used: set[str] = set()
    for index, clip in enumerate(clips):
        start = 0.0 if index == 0 else result[-1]["end"]
        end = round(float(clip["timeline_end"]), 3)
        if index == len(clips) - 1 and duration:
            end = round(float(duration), 3)
        segment = new_segment(index + 1, start, end)
        existing = clip.get("segment_id")
        if isinstance(existing, str) and existing and existing not in used:
            segment["id"] = existing
        while segment["id"] in used:
            segment["id"] += "_1"
        used.add(segment["id"])
        result.append(segment)
    return result


def allocate_id(used: set[str]) -> str:
    index = 1
    while f"seg_{index:03d}" in used:
        index += 1
    value = f"seg_{index:03d}"
    used.add(value)
    return value


def duration_of(directory: Path) -> float:
    rhythm = read_json(directory / "work" / "rhythm.json", {}) or {}
    plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
    return float(rhythm.get("duration") or plan.get("audio_duration") or 0.0)


def review_marks(directory: Path) -> list[dict[str, Any]]:
    payload = read_json(directory / "work" / "review.json", {}) or {}
    return [dict(item) for item in payload.get("clips") or [] if isinstance(item, dict)]


def get_cuts(directory: Path, persist: bool = True) -> dict[str, Any]:
    from auto_amv.api.review import load_rhythm

    work = directory / "work"
    path = work / "cut_segments.json"
    rhythm = load_rhythm(directory)
    duration = float(rhythm.get("duration") or 0.0)
    plan = read_json(work / "edit_decision.json", {}) or {}
    stored = read_json(path)
    if isinstance(stored, dict) and isinstance(stored.get("segments"), list):
        stored = deepcopy(stored)
        # Reflect changes made through the legacy review API when no draft is pending.
        applied = stored.get("applied_segments") or []
        clips = plan.get("clips") or []
        if clips and applied and not _matches(applied, clips):
            segments = segments_from_plan(plan, duration)
            old_by_id = {item["id"]: item for item in applied}
            for index, segment in enumerate(segments):
                old = old_by_id.get(clips[index].get("segment_id")) if clips[index].get("segment_id") else None
                if old is None and index < len(applied) and len(applied) == len(clips):
                    old = applied[index]
                if old is not None:
                    segment.update({k: deepcopy(v) for k, v in old.items() if k not in {"start", "end"}})
            _unique_ids(segments)
            stored["applied_segments"] = deepcopy(segments)
            if not stored.get("pending"):
                stored["segments"] = deepcopy(segments)
            if persist:
                write_json(path, stored)
        return stored

    if plan.get("clips"):
        segments = segments_from_plan(plan, duration)
        locked = {int(item.get("index") or 0) for item in review_marks(directory) if item.get("locked")}
        for index, segment in enumerate(segments):
            segment["locked"] = index in locked
        applied = deepcopy(segments)
    else:
        config = read_json(work / "analysis_config.json", {}) or {}
        segments = [
            new_segment(index + 1, item["start"], item["end"])
            for index, item in enumerate(build_beat_segments(rhythm, config))
        ]
        segments = normalize_generated(segments, duration)
        applied = []
    stored = {
        "revision": 1,
        "segments": segments,
        "applied_segments": applied,
        "pending": not bool(applied),
        "conflicts": [],
    }
    if persist:
        write_json(path, stored)
    return stored


def _unique_ids(segments: list[dict[str, Any]]) -> None:
    used: set[str] = set()
    reserved = {str(item["id"]) for item in segments}
    for item in segments:
        if item["id"] in used:
            item["id"] = allocate_id(reserved)
        used.add(item["id"])


def _matches(segments: list[dict[str, Any]], clips: list[dict[str, Any]]) -> bool:
    if len(segments) != len(clips):
        return False
    for segment, clip in zip(segments, clips):
        if abs(float(segment["start"]) - float(clip["timeline_start"])) > 0.051:
            return False
        if abs(float(segment["end"]) - float(clip["timeline_end"])) > 0.051:
            return False
    return True


def normalize_generated(segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    duration = round(float(duration), 3)
    if not segments:
        return [new_segment(1, 0.0, duration)]
    result = deepcopy(segments)
    result[0]["start"] = 0.0
    for previous, current in zip(result, result[1:]):
        current["start"] = previous["end"]
    result[-1]["end"] = duration
    return result


def catalog_of(videos: list[dict[str, Any]]) -> dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]]:
    result = {}
    for video in videos:
        for scene in video.get("scenes") or []:
            result[(str(video.get("id")), int(scene.get("id") or 0))] = (video, scene)
    return result


def validate_cuts(
    incoming: Any,
    duration: float,
    videos: list[dict[str, Any]],
    previous: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(incoming, dict):
        incoming = incoming.get("segments")
    if not isinstance(incoming, list) or not incoming or len(incoming) > 2000:
        raise EditConflict("畫面切點格式無效")
    duration = round(float(duration), 3)
    catalog = catalog_of(videos)
    video_ids = {str(video.get("id")) for video in videos}
    old = {item["id"]: item for item in previous}
    used: set[str] = set()
    for item in incoming:
        if not isinstance(item, dict):
            raise EditConflict("畫面切點格式無效")
        ident = item.get("id")
        if ident is not None and ident != "":
            if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", ident):
                raise EditConflict("畫面段落編號無效")
            if ident in used:
                raise EditConflict("畫面段落編號重複")
            used.add(ident)

    result = []
    cursor = 0.0
    for index, item in enumerate(incoming):
        ident = item.get("id") or allocate_id(used)
        start = round(number(item.get("start")), 3)
        end = round(number(item.get("end")), 3)
        if abs(start - cursor) > EPS:
            raise EditConflict(f"第 {index + 1} 段與相鄰段落之間有空隙或重疊")
        start = cursor
        if index == len(incoming) - 1:
            if abs(end - duration) > EPS:
                raise EditConflict("畫面切點必須覆蓋到歌曲結束")
            end = duration
        prior = old.get(ident)
        unchanged_bounds = prior is not None and same(prior["start"], start) and same(prior["end"], end)
        if end <= start:
            raise EditConflict(f"第 {index + 1} 段結束時間必須晚於開始時間")
        if end - start < MIN_CUT - 0.0001 and not (unchanged_bounds or len(incoming) == 1):
            raise EditConflict(f"第 {index + 1} 段短於 {MIN_CUT} 秒")

        video_id = item.get("preferred_video_id")
        scene_id = item.get("preferred_scene_id")
        if video_id == "":
            video_id = None
        if scene_id == "":
            scene_id = None
        if video_id is not None:
            video_id = str(video_id)
            if video_id not in video_ids:
                raise EditConflict("找不到這個來源影片", status=404)
        if scene_id is not None:
            scene_id = integer(scene_id, "鏡頭編號")
            if video_id is None or (video_id, scene_id) not in catalog:
                raise EditConflict("找不到這個來源鏡頭", status=404)

        locked = item.get("locked", False)
        if not isinstance(locked, bool):
            raise EditConflict("鎖定設定格式無效")
        origin = item.get("origin") or ("manual" if prior is None else prior.get("origin", "auto"))
        if origin not in {"auto", "manual"}:
            raise EditConflict("畫面切點來源無效")
        note = item.get("note") or ""
        purpose = item.get("purpose") or "normal"
        if not isinstance(note, str) or len(note) > 500:
            raise EditConflict("備註請縮到 500 字以內")
        if not isinstance(purpose, str) or len(purpose) > 40:
            raise EditConflict("段落用途格式無效")
        segment = {
            "id": ident,
            "start": start,
            "end": end,
            "origin": origin,
            "locked": locked,
            "preferred_video_id": video_id,
            "preferred_scene_id": scene_id,
            "note": note,
            "purpose": purpose,
        }
        if prior is not None:
            changed = any(
                segment[field] != prior.get(field)
                for field in ("start", "end", "preferred_video_id", "preferred_scene_id", "purpose")
            )
            if prior.get("locked") and locked:
                if not same(prior["start"], start) or not same(prior["end"], end):
                    raise EditConflict(f"第 {index + 1} 段已鎖定，請先解鎖再調整切點", status=409)
                if (
                    prior.get("preferred_video_id") != video_id
                    or prior.get("preferred_scene_id") != scene_id
                ):
                    raise EditConflict(f"第 {index + 1} 段已鎖定，請先解鎖再更換素材", status=409)
            if changed:
                segment["origin"] = "manual"
        result.append(segment)
        cursor = end

    new_ids = {item["id"] for item in result}
    for prior in previous:
        if prior.get("locked") and prior["id"] not in new_ids:
            raise EditConflict("已鎖定的段落不能刪除，請先解鎖", status=409)
    return result


def cuts_differ(segments: list[dict[str, Any]], applied: list[dict[str, Any]]) -> bool:
    if len(segments) != len(applied):
        return True
    fields = ("id", "start", "end", "preferred_video_id", "preferred_scene_id", "purpose")
    for left, right in zip(segments, applied):
        for field in fields:
            if field in {"start", "end"}:
                if not same(left[field], right[field]):
                    return True
            elif left.get(field) != right.get(field):
                return True
    return False


def mapped_clips(directory: Path, cuts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
    clips = plan.get("clips") or []
    applied = cuts.get("applied_segments") or []
    result = {}
    for index, clip in enumerate(clips):
        ident = None
        if index < len(applied):
            ident = applied[index]["id"]
        elif clip.get("segment_id"):
            ident = clip["segment_id"]
        if ident is not None:
            result[str(ident)] = dict(clip)
    return result


def sync_locks(directory: Path, cuts: dict[str, Any], job_id: str) -> None:
    """Write cut locks into legacy review marks for clips matching the current plan."""
    from auto_amv.api.review import save_review_marks

    plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
    clips = plan.get("clips") or []
    if not clips:
        return
    segments = {item["id"]: item for item in cuts["segments"]}
    applied = cuts.get("applied_segments") or []
    marks = {int(item.get("index") or 0): item for item in review_marks(directory)}
    changed = False
    for index in range(len(clips)):
        if index >= len(applied):
            continue
        segment = segments.get(applied[index]["id"])
        locked = bool(segment and segment.get("locked"))
        mark = marks.get(index) or {"index": index, "marks": [], "comment": "", "locked": False}
        if bool(mark.get("locked")) != locked:
            mark = dict(mark)
            mark["locked"] = locked
            marks[index] = mark
            changed = True
    if changed:
        payload = {"clips": [marks[index] for index in sorted(marks)]}
        save_review_marks(directory, job_id, payload, len(clips), sync_cuts=False)


def sync_marks_to_cuts(directory: Path) -> None:
    path = directory / "work" / "cut_segments.json"
    cuts = read_json(path)
    if not isinstance(cuts, dict):
        return
    locked = {int(item.get("index") or 0) for item in review_marks(directory) if item.get("locked")}
    applied = cuts.get("applied_segments") or []
    states = {item["id"]: index in locked for index, item in enumerate(applied)}
    for field in ("segments", "applied_segments"):
        for item in cuts.get(field) or []:
            if item["id"] in states:
                item["locked"] = states[item["id"]]
    write_json(path, cuts)


def reset_cuts(
    directory: Path,
    cuts: dict[str, Any],
    rhythm: dict[str, Any],
    config: dict[str, Any],
    keep_manual: bool,
) -> list[dict[str, Any]]:
    duration = round(float(rhythm["duration"]), 3)
    generated = build_beat_segments(rhythm, config)
    preserved = [
        deepcopy(item)
        for item in cuts["segments"]
        if item.get("locked") or (keep_manual and item.get("origin") == "manual")
    ]
    used = {item["id"] for item in preserved}
    boundaries = sorted({round(float(item["start"]), 3) for item in generated} | {0.0, duration})
    result: list[dict[str, Any]] = []

    def fill(start: float, end: float) -> None:
        if end - start <= EPS:
            return
        points = [start]
        for boundary in boundaries:
            if boundary - points[-1] >= MIN_CUT - EPS and end - boundary >= MIN_CUT - EPS:
                points.append(boundary)
        points.append(end)
        for left, right in zip(points, points[1:]):
            segment = new_segment(1, left, right)
            segment["id"] = allocate_id(used)
            result.append(segment)

    cursor = 0.0
    for item in preserved:
        fill(cursor, float(item["start"]))
        result.append(item)
        cursor = float(item["end"])
    fill(cursor, duration)
    return result


def applied_materials(directory: Path) -> list[dict[str, Any]]:
    work = directory / "work"
    state = read_json(work / "project_materials.json")
    if isinstance(state, dict) and isinstance(state.get("applied"), list):
        return deepcopy(state["applied"])
    return load_scene_overrides(work)


def materials_pending(directory: Path) -> bool:
    work = directory / "work"
    return applied_materials(directory) != load_scene_overrides(work)


def material_ranges(scene: dict[str, Any]) -> list[dict[str, float]]:
    parts = scene.get("material_parts")
    if isinstance(parts, list) and parts:
        return [
            {"start_time": float(part["start_time"]), "end_time": float(part["end_time"])}
            for part in parts
        ]
    return [{"start_time": float(scene["start_time"]), "end_time": float(scene["end_time"])}]


def clip_part(clip: dict[str, Any], scene: Optional[dict[str, Any]]) -> Optional[int]:
    if scene is None or scene.get("material_status") == "excluded":
        return None
    start = float(clip.get("source_start") or 0.0)
    end = start + float(clip.get("source_duration") or 0.0)
    tolerance = 0.002 if scene.get("material_parts") or scene.get("material_status") else 0.05
    for index, part in enumerate(material_ranges(scene)):
        if start >= part["start_time"] - tolerance and end <= part["end_time"] + tolerance:
            return index
    return None


def save_materials(directory: Path, job_id: str, incoming: Any) -> None:
    from auto_amv.api.review import load_raw_videos

    if isinstance(incoming, dict):
        incoming = incoming.get("materials")
    if not isinstance(incoming, list):
        raise EditConflict("素材格式無效")
    work = directory / "work"
    catalog = catalog_of(load_raw_videos(directory))
    current = load_scene_overrides(work)
    overrides = {key_of(item): dict(item) for item in current}
    seen = set()
    for item in incoming:
        if not isinstance(item, dict) or item.get("video_id") is None or item.get("scene_id") is None:
            raise EditConflict("素材缺少影片或鏡頭編號")
        key = (str(item["video_id"]), integer(item["scene_id"], "鏡頭編號"))
        if key not in catalog:
            raise EditConflict("找不到這個來源鏡頭", status=404)
        if key in seen:
            raise EditConflict("同一鏡頭只能有一筆素材設定")
        seen.add(key)
        scene = catalog[key][1]
        original_start = float(scene["start_time"])
        original_end = float(scene["end_time"])
        if item.get("reset"):
            overrides.pop(key, None)
            continue
        previous = overrides.get(key) or {}
        start = number(item.get("start_time", previous.get("start_time", original_start)))
        end = number(item.get("end_time", previous.get("end_time", original_end)))
        if start < original_start - EPS or end > original_end + EPS:
            raise EditConflict("素材範圍必須位於原始鏡頭內")
        start = max(start, original_start)
        end = min(end, original_end)
        if end - start < 0.4 - 0.0001:
            raise EditConflict("裁切後的鏡頭太短")
        status = item.get("status", previous.get("status", "available"))
        if status not in {"available", "preferred", "excluded"}:
            raise EditConflict("不支援的素材狀態")
        note = item.get("note", previous.get("note", "")) or ""
        if not isinstance(note, str) or len(note) > 500:
            raise EditConflict("備註請縮到 500 字以內")
        parts_in = item.get("parts", previous.get("parts") or [])
        if parts_in is None:
            parts_in = []
        if not isinstance(parts_in, list) or len(parts_in) > 100:
            raise EditConflict("分割素材格式無效")
        parts = []
        cursor = start
        for part in parts_in:
            if not isinstance(part, dict):
                raise EditConflict("分割素材格式無效")
            left = number(part.get("start_time"))
            right = number(part.get("end_time"))
            if "parts" not in item:
                left = max(left, start)
                right = min(right, end)
                if right - left < 0.4 - 0.0001:
                    continue
            if left < start - EPS or right > end + EPS or left < cursor - EPS:
                raise EditConflict("分割素材必須依序位於保留範圍內，且不能重疊")
            left = max(left, start)
            right = min(right, end)
            if right - left < 0.4 - 0.0001:
                raise EditConflict("分割後的素材太短")
            parts.append({"start_time": round(left, 3), "end_time": round(right, 3)})
            cursor = right
        if len(parts) == 1 and same(parts[0]["start_time"], start) and same(parts[0]["end_time"], end):
            parts = []
        overrides[key] = {
            "video_id": key[0],
            "scene_id": key[1],
            "start_time": round(start, 3),
            "end_time": round(end, 3),
            "status": status,
            "parts": parts,
            "note": note,
        }

    state_path = work / "project_materials.json"
    if not state_path.exists():
        write_json(state_path, {"applied": current})
    write_json(
        work / "scene_overrides.json",
        {
            "job_id": job_id,
            "scenes": sorted(overrides.values(), key=lambda entry: (entry["video_id"], int(entry["scene_id"]))),
        },
    )


def _preference_matches(segment: dict[str, Any], video_id: str, scene_id: int) -> bool:
    preferred_video = segment.get("preferred_video_id")
    preferred_scene = segment.get("preferred_scene_id")
    if preferred_video is not None and str(preferred_video) != video_id:
        return False
    if preferred_scene is not None and int(preferred_scene) != scene_id:
        return False
    return True


def _fit(
    start: float,
    end: float,
    need: float,
    preferred_start: Optional[float] = None,
) -> Optional[tuple[float, float, float]]:
    available = end - start
    if available <= 0 or need <= 0:
        return None
    if available + 0.0005 >= need:
        take = min(need, available)
        rate = 1.0
    elif available / need >= SPEED_MIN - 0.00001:
        take = available
        rate = available / need
    else:
        return None
    take = math.floor(take * 1000 + 1e-6) / 1000 if take < need else round(take, 3)
    if take > available + 0.00001:
        take = math.floor(available * 1000) / 1000
    if preferred_start is not None and preferred_start >= start - EPS and preferred_start + take <= end + EPS:
        source = max(start, min(float(preferred_start), end - take))
    else:
        source = start + max(0.0, (available - take) / 2)
    source = round(source, 3)
    if source < start:
        source = math.ceil(start * 1000 - 1e-6) / 1000
    if source + take > end + 0.00001:
        source = math.floor((end - take) * 1000 + 1e-6) / 1000
    if source < start - 0.00001:
        return None
    if take <= 0:
        return None
    if rate != 1.0:
        rate = take / need
    return round(source, 3), round(take, 3), round(rate, 4)


class _StoredText:
    """Text samples of the scenes in one planning run, judged against the current subtitles."""

    def __init__(self, config: Optional[dict[str, Any]]):
        self.config = config
        self.bands: Optional[tuple] = None
        self.scenes: dict[int, tuple[dict[str, Any], list[dict[str, Any]], list[tuple[float, float]]]] = {}

    def spans(self, scene: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[float, float]]]:
        if not scene.get("text_samples"):
            return [], []
        entry = self.scenes.get(id(scene))
        if entry is None:
            samples = _stored_text(scene)
            spans: list[tuple[float, float]] = []
            if samples:
                if self.bands is None:
                    self.bands = _subtitle_bands(self.config)
                spans = _text_spans(samples, self.bands)
            entry = self.scenes[id(scene)] = (scene, samples, spans)
        return entry[1], entry[2]

    def place(
        self,
        scene: dict[str, Any],
        start: float,
        end: float,
        fitted: tuple[float, float, float],
    ) -> tuple[tuple[float, float, float], bool]:
        """Move a fitted clip off stored text. Returns the clip and whether it is clear."""
        samples, spans = self.spans(scene)
        if not spans:
            return fitted, True
        source, take, rate = fitted
        moved = _clear_start(samples, start, end, source, take, self.bands, spans)
        if moved is None:
            return fitted, False
        return (moved, take, rate), True


def plan_fixed(
    directory: Path,
    cuts: dict[str, Any],
    config: dict[str, Any],
    mode: str = "cuts",
) -> dict[str, Any]:
    from auto_amv.api.review import load_lyrics, load_raw_videos, load_rhythm

    work = directory / "work"
    raw = load_raw_videos(directory)
    overrides = load_scene_overrides(work)
    videos = apply_scene_overrides(raw, overrides)
    previous_overrides = applied_materials(directory)
    rhythm = load_rhythm(directory)
    lyrics = load_lyrics(directory)
    duration = float(rhythm.get("duration") or 0.0)
    segments = cuts["segments"]
    previous_plan = read_json(work / "edit_decision.json", {}) or {}
    previous = mapped_clips(directory, cuts)
    applied = {item["id"]: item for item in cuts.get("applied_segments") or []}
    catalog = catalog_of(videos)
    marks = review_marks(directory)
    replace_ids = set()
    previous_order = [item["id"] for item in cuts.get("applied_segments") or []]
    for mark in marks:
        index = int(mark.get("index") or 0)
        if "replace" in (mark.get("marks") or []) and index < len(previous_order):
            replace_ids.add(previous_order[index])

    locked_marks = {
        previous_order[int(mark.get("index") or 0)]
        for mark in marks
        if mark.get("locked") and int(mark.get("index") or 0) < len(previous_order)
    }
    pending_replacements: set[str] = set()
    for segment in segments:
        ident = segment["id"]
        old_clip = previous.get(ident)
        if (
            ident in replace_ids
            and old_clip is not None
            and not segment.get("locked")
            and ident not in locked_marks
            and not old_clip.get("review_replacement_done")
        ):
            pending_replacements.add(ident)

    def override_map(items: list[dict[str, Any]]) -> dict[tuple[str, int], Any]:
        return {key_of(item): item for item in items}

    before_map = override_map(previous_overrides)
    after_map = override_map(overrides)
    newly_preferred = {
        key
        for key, item in after_map.items()
        if item.get("status") == "preferred" and (before_map.get(key) or {}).get("status") != "preferred"
    }

    editing = config.get("editing") or {}
    visual_weight = float(editing.get("visual_weight", 0.45))
    character_weight = float(editing.get("character_weight", 0.12))
    remain = max(0.0, 1.0 - visual_weight - character_weight)
    # Only stored vectors are read here: this also runs inside API requests.
    semantic = _semantic_index(config, videos, work)
    keyword_scale = _keyword_lyric_scale(config)
    duplicate_penalty = _duplicate_penalty(config) if semantic is not None else 0.0
    duplicates = _NearDuplicates(semantic) if semantic is not None and duplicate_penalty else None
    stored_text = _StoredText(config)

    def row_of(video_id: Any, scene_id: Any) -> Optional[int]:
        return semantic.row(video_id, scene_id) if semantic is not None else None

    candidates: list[dict[str, Any]] = []
    for (video_id, scene_id), (video, scene) in catalog.items():
        if (
            scene.get("material_status") == "excluded"
            or scene.get("interstitial")
            or scene.get("static")
        ):
            continue
        for part_index, part in enumerate(material_ranges(scene)):
            candidates.append(
                {
                    "video_id": video_id,
                    "scene_id": scene_id,
                    "part": part_index,
                    "start": part["start_time"],
                    "end": part["end_time"],
                    "video": video,
                    "scene": scene,
                    "row": row_of(video_id, scene_id),
                    "text_penalty": _small_text_penalty(scene, config),
                }
            )

    def conflict_with(candidate_video: str, candidate_scene: int, part: Optional[int], clip: dict[str, Any], chosen: dict[str, Any]) -> bool:
        other_video, other_scene_id = key_of(chosen)
        other = catalog.get((other_video, other_scene_id))
        if other is None:
            return False
        scene = catalog[(candidate_video, candidate_scene)][1]
        other_scene = other[1]
        if (candidate_video, candidate_scene) == (other_video, other_scene_id):
            other_part = clip_part(chosen, other_scene)
            return part is None or other_part is None or part == other_part
        if candidate_video == other_video:
            group = scene.get("scene_group")
            if group is not None and other_scene.get("scene_group") is not None and int(group) == int(other_scene["scene_group"]):
                return True
            left = float(clip["source_start"])
            right = left + float(clip["source_duration"])
            other_left = float(chosen["source_start"])
            other_right = other_left + float(chosen["source_duration"])
            if min(right, other_right) - max(left, other_left) > 0.05:
                return True
        return scenes_are_duplicate(scene, other_scene, candidate_video, other_video, config)

    def compatible(clip: dict[str, Any], selected: dict[int, dict[str, Any]], ignore: Optional[int] = None) -> bool:
        video_id, scene_id = key_of(clip)
        entry = catalog.get((video_id, scene_id))
        if entry is None:
            return False
        part = clip_part(clip, entry[1])
        for index, chosen in selected.items():
            if index != ignore and conflict_with(video_id, scene_id, part, clip, chosen):
                return False
        return True

    reserved: dict[int, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []

    def unchanged(segment: dict[str, Any]) -> bool:
        old = applied.get(segment["id"])
        return old is not None and not cuts_differ([segment], [old])

    def valid_previous(segment: dict[str, Any], clip: Optional[dict[str, Any]]) -> bool:
        if clip is None:
            return False
        if not same(segment["start"], clip["timeline_start"]) or not same(segment["end"], clip["timeline_end"]):
            # Legacy plans can differ from the audio duration by a few milliseconds.
            if abs(float(segment["start"]) - float(clip["timeline_start"])) > 0.051 or abs(
                float(segment["end"]) - float(clip["timeline_end"])
            ) > 0.051:
                return False
        video_id, scene_id = key_of(clip)
        entry = catalog.get((video_id, scene_id))
        if entry is None:
            return False
        scene = entry[1]
        if scene.get("interstitial") or scene.get("static"):
            return False
        if clip_part(clip, scene) is None:
            return False
        if previous_plan.get("draft_pending"):
            rate = float(clip.get("playback_rate") or 1.0)
            if float(clip.get("source_duration") or 0.0) <= 0 or not SPEED_MIN - 0.001 <= rate <= SPEED_MAX + 0.001:
                return False
        return _preference_matches(segment, video_id, scene_id)

    for index, segment in enumerate(segments):
        if not segment.get("locked"):
            continue
        clip = previous.get(segment["id"])
        if clip is None:
            continue
        if not valid_previous(segment, clip) or not compatible(clip, reserved):
            conflicts.append(
                {
                    "segment_id": segment["id"],
                    "index": index,
                    "locked": True,
                    "reason": "鎖定段落的素材已排除、範圍不足或與其他段落衝突，請解鎖或更換素材",
                }
            )
            continue
        kept = deepcopy(clip)
        kept["segment_id"] = segment["id"]
        kept["timeline_start"] = segment["start"]
        kept["timeline_end"] = segment["end"]
        reserved[index] = kept

    if conflicts:
        from auto_amv.pipeline.draft_edit import conflict_message

        for item in conflicts:
            segment = segments[item["index"]]
            item.update(start=segment["start"], end=segment["end"])
        raise EditConflict(
            conflict_message(conflicts, "鎖定段落與素材設定衝突，原剪輯表未變更"),
            conflicts,
            409,
        )

    if mode == "materials":
        for index, segment in enumerate(segments):
            if index in reserved:
                continue
            clip = previous.get(segment["id"])
            if (
                clip is not None
                and segment["id"] not in pending_replacements
                and unchanged(segment)
                and valid_previous(segment, clip)
                and compatible(clip, reserved)
            ):
                kept = deepcopy(clip)
                kept["segment_id"] = segment["id"]
                kept["timeline_start"] = segment["start"]
                kept["timeline_end"] = segment["end"]
                reserved[index] = kept

    def place(
        segment: dict[str, Any], candidate: dict[str, Any]
    ) -> tuple[Optional[tuple[float, float, float]], bool]:
        need = float(segment["end"]) - float(segment["start"])
        old = previous.get(segment["id"])
        preferred_start = None
        if old is not None and key_of(old) == (candidate["video_id"], candidate["scene_id"]):
            preferred_start = float(old.get("source_start") or 0.0)
        fitted = _fit(candidate["start"], candidate["end"], need, preferred_start)
        if fitted is None or (preferred_start is not None and old.get("manual_source")):
            return fitted, True
        return stored_text.place(candidate["scene"], candidate["start"], candidate["end"], fitted)

    def make_clip(index: int, segment: dict[str, Any], candidate: dict[str, Any]) -> Optional[dict[str, Any]]:
        need = float(segment["end"]) - float(segment["start"])
        old = previous.get(segment["id"])
        fitted, _ = place(segment, candidate)
        if fitted is None:
            return None
        source, take, rate = fitted
        video, scene = candidate["video"], candidate["scene"]
        section = section_at(rhythm.get("sections") or [], float(segment["start"])) or {}
        label = str(section.get("label") or "")
        previous_label = ""
        if index > 0:
            prior_section = section_at(rhythm.get("sections") or [], float(segments[index - 1]["start"])) or {}
            previous_label = str(prior_section.get("label") or "")
        transition = _choose_transition(index, len(segments), label, previous_label, need)
        if old is not None and key_of(old) == (candidate["video_id"], candidate["scene_id"]):
            transition = str(old.get("transition") or transition)
        if segment.get("purpose") in {"insert", "fast", "high_speed", "高速穿插"}:
            transition = "cut"
        preserved: dict[str, Any] = {}
        if old is not None:
            if old.get("manual_transition"):
                transition = str(old.get("transition") or "cut")
                preserved["manual_transition"] = True
            for flag in ("draft_head", "draft_tail"):
                if flag in old:
                    preserved[flag] = old[flag]
            if old.get("manual_source") and key_of(old) == (candidate["video_id"], candidate["scene_id"]):
                preserved["manual_source"] = True
            if segment["id"] in pending_replacements:
                preserved["review_replacement_done"] = True
            elif old.get("review_replacement_done"):
                preserved["review_replacement_done"] = True
        return {
            **preserved,
            "index": index,
            "segment_id": segment["id"],
            "timeline_start": segment["start"],
            "timeline_end": segment["end"],
            "video_id": candidate["video_id"],
            "video_path": str(video.get("path") or ""),
            "scene_id": candidate["scene_id"],
            "source_start": source,
            "source_duration": take,
            "playback_rate": rate,
            "window_start": round(float(candidate["start"]), 3),
            "window_end": round(float(candidate["end"]), 3),
            "section": label,
            "caption": str(scene.get("caption") or ""),
            "lyric": _lyric_at(lyrics, float(segment["start"]), float(segment["end"])),
            "vector": scene.get("vector"),
            "transition": transition,
        }

    ranked_cache: dict[int, list[dict[str, Any]]] = {}
    scored_cache: dict[int, list[tuple[float, dict[str, Any]]]] = {}

    def ranked(index: int) -> list[dict[str, Any]]:
        if index in ranked_cache:
            return ranked_cache[index]
        segment = segments[index]
        need = float(segment["end"]) - float(segment["start"])
        section = section_at(rhythm.get("sections") or [], float(segment["start"])) or {}
        label = str(section.get("label") or "")
        lyric = _lyric_at(lyrics, float(segment["start"]), float(segment["end"]))
        old = previous.get(segment["id"])
        span_scores = None
        if semantic is not None and semantic.lyric_weight:
            span_scores = semantic.span_scores(lyrics, float(segment["start"]), float(segment["end"]))
        scored = []
        for candidate in candidates:
            video_id, scene_id = candidate["video_id"], candidate["scene_id"]
            replacing = segment["id"] in pending_replacements and old is not None
            if replacing:
                old_key = key_of(old)
                if (video_id, scene_id) == old_key:
                    continue
                old_entry = catalog.get(old_key)
                if old_entry and scenes_are_duplicate(
                    candidate["scene"], old_entry[1], video_id, old_key[0], config
                ):
                    continue
            if not _preference_matches(segment, video_id, scene_id):
                prior = applied.get(segment["id"]) or {}
                old_preference = (
                    replacing
                    and _preference_matches(segment, *key_of(old))
                    and prior.get("preferred_video_id") == segment.get("preferred_video_id")
                    and prior.get("preferred_scene_id") == segment.get("preferred_scene_id")
                )
                if not old_preference:
                    continue
                # Keep a preferred video, but release a preference for the rejected scene.
                if (
                    segment.get("preferred_video_id") is not None
                    and str(segment.get("preferred_video_id")) != video_id
                ):
                    continue
            length = candidate["end"] - candidate["start"]
            if length + 0.001 < need * SPEED_MIN:
                continue
            scene = candidate["scene"]
            score = (
                _length_fit(length, need) * remain
                + float(scene.get("visual_score") or 0.5) * visual_weight
                + float(scene.get("character_score") or 0.0) * character_weight
            )
            score += _section_scene_bonus(label, {
                "motion": float(scene.get("motion") or 0.0),
                "shot_scale": str(scene.get("shot_scale") or "medium"),
                "mood": str(scene.get("mood") or "calm"),
            })
            lyric_bonus = _lyric_scene_bonus(lyric, {
                "caption": str(scene.get("caption") or ""),
                "shot_scale": str(scene.get("shot_scale") or "medium"),
                "mood": str(scene.get("mood") or "calm"),
            })
            row = candidate["row"]
            if span_scores is not None and row is not None:
                score += lyric_bonus * keyword_scale
                score += semantic.lyric_bonus(span_scores, row)
            else:
                score += lyric_bonus
            if candidate["text_penalty"]:
                score -= candidate["text_penalty"]
            if not scene.get("has_text") and stored_text.spans(scene)[1] and not place(segment, candidate)[1]:
                score -= 1.5
            if (
                duplicates is not None
                and replacing
                and row is not None
                and semantic.near_duplicate(row, row_of(*key_of(old)))
            ):
                score -= duplicate_penalty
            if length + 0.0005 >= need:
                score += 1.0
            if scene.get("material_status") == "preferred":
                score += 2.0
            if scene.get("has_text"):
                score -= 1.5
            if old is not None and key_of(old) == (video_id, scene_id):
                if segment["id"] in replace_ids:
                    score -= 3.0
                else:
                    score += 0.8
            purpose = str(segment.get("purpose") or "")
            if purpose in {"insert", "fast", "high_speed", "高速穿插"}:
                score += min(0.3, float(scene.get("motion") or 0.0))
            scored.append((score, candidate))
        scored.sort(key=lambda pair: -pair[0])
        result = [candidate for _, candidate in scored]
        ranked_cache[index] = result
        scored_cache[index] = scored
        return result

    def label_at(index: int) -> str:
        section = section_at(rhythm.get("sections") or [], float(segments[index]["start"])) or {}
        return str(section.get("label") or "")

    def ranked_for(index: int, selected: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        """Ranking adjusted for the clips already chosen around this segment."""
        order = ranked(index)
        if semantic is None or not selected or not order:
            return order
        joins = []
        for side in (index - 1, index + 1):
            if side in selected:
                other = row_of(*key_of(selected[side]))
                same_section = _same_section(label_at(side), label_at(index))
                if other is not None and same_section is not None:
                    joins.append((other, same_section))
        near: set[int] = set()
        if duplicates is not None:
            for chosen in selected.values():
                other = row_of(*key_of(chosen))
                if other is not None:
                    near.update(duplicates.near(other))
        if not joins and not near:
            return order
        adjusted = []
        for score, candidate in scored_cache[index]:
            row = candidate["row"]
            if row is not None:
                if joins:
                    score += sum(semantic.flow_bonus(other, row, flag) for other, flag in joins) / len(joins)
                if row in near:
                    score -= duplicate_penalty
            adjusted.append((score, candidate))
        adjusted.sort(key=lambda pair: -pair[0])
        return [candidate for _, candidate in adjusted]

    base = dict(reserved)
    if mode == "cuts":
        # Keep stable, unchanged selections unless a preferred material should replace them.
        for index, segment in enumerate(segments):
            if index in base:
                continue
            clip = previous.get(segment["id"])
            if clip is None or not unchanged(segment) or not valid_previous(segment, clip):
                continue
            if segment["id"] in replace_ids:
                continue
            scene = catalog[key_of(clip)][1]
            if newly_preferred and scene.get("material_status") != "preferred" and segment.get("preferred_video_id") is None:
                continue
            if compatible(clip, base):
                kept = deepcopy(clip)
                kept["segment_id"] = segment["id"]
                kept["timeline_start"] = segment["start"]
                kept["timeline_end"] = segment["end"]
                base[index] = kept

    def attempt(initial: dict[int, dict[str, Any]], order_kind: str) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        selected = dict(initial)
        remaining = [index for index in range(len(segments)) if index not in selected]

        def priority(index: int):
            segment = segments[index]
            explicit = 0 if segment.get("preferred_scene_id") is not None else 1 if segment.get("preferred_video_id") is not None else 2
            if order_kind == "longest":
                return explicit, -(float(segment["end"]) - float(segment["start"])), index
            if order_kind == "constrained":
                return explicit, len(ranked(index)), index
            return explicit, index

        remaining.sort(key=priority)
        failed = []
        for index in remaining:
            segment = segments[index]
            chosen = None
            for candidate in ranked_for(index, selected):
                clip = make_clip(index, segment, candidate)
                if clip is not None and compatible(clip, selected):
                    chosen = clip
                    break
            if chosen is None:
                failed.append(
                    {
                        "segment_id": segment["id"],
                        "index": index,
                        "locked": bool(segment.get("locked")),
                        "reason": "找不到符合這段長度與素材限制的鏡頭，請換鏡、調整切點或恢復素材",
                    }
                )
            else:
                selected[index] = chosen
        return selected, failed

    selected, failed = attempt(base, "sequential")
    if failed and base != reserved:
        # Release automatically retained clips before declaring the edit impossible.
        retry, retry_failed = attempt(reserved, "constrained")
        if len(retry_failed) < len(failed):
            selected, failed = retry, retry_failed
    if failed:
        retry, retry_failed = attempt(reserved, "longest")
        if len(retry_failed) < len(failed):
            selected, failed = retry, retry_failed
    if failed:
        from auto_amv.pipeline.draft_edit import conflict_message

        ordered = sorted(failed, key=lambda item: item["index"])
        for item in ordered:
            segment = segments[item["index"]]
            item.update(start=segment["start"], end=segment["end"])
        raise EditConflict(
            conflict_message(ordered, f"有 {len(failed)} 段找不到合適素材，原剪輯表未變更"),
            ordered,
            409,
        )

    clips = []
    for index, segment in enumerate(segments):
        clip = dict(selected[index])
        clip["index"] = index
        clip["segment_id"] = segment["id"]
        clips.append(clip)
    plan = dict(previous_plan)
    plan.update(
        {
            "audio_duration": duration,
            "bpm": rhythm.get("bpm"),
            "clip_count": len(clips),
            "clips": clips,
            "director_source": previous_plan.get("director_source") or "rules",
            "fixed_cuts": True,
        }
    )
    try:
        return validate_edit(plan, videos, duration)
    except ValueError as exc:
        from auto_amv.pipeline.draft_edit import validation_conflict

        raise validation_conflict(exc, plan, segments) from exc


def commit_plan(directory: Path, job_id: str, cuts: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    work = directory / "work"
    old_order = [item["id"] for item in cuts.get("applied_segments") or []]
    old_marks = {}
    for mark in review_marks(directory):
        index = int(mark.get("index") or 0)
        if index < len(old_order):
            old_marks[old_order[index]] = mark
    previous_clips = mapped_clips(directory, cuts)
    new_clips = plan.get("clips") or []
    cuts = deepcopy(cuts)
    new_marks = []
    for index, segment in enumerate(cuts["segments"]):
        mark = dict(old_marks.get(segment["id"]) or {"marks": [], "comment": ""})
        mark["index"] = index
        mark["locked"] = bool(segment.get("locked"))
        mark["marks"] = list(mark.get("marks") or [])
        if "replace" in mark["marks"] and index < len(new_clips):
            clip = new_clips[index]
            old_clip = previous_clips.get(segment["id"])
            replaced = bool(clip.get("review_replacement_done")) or (
                old_clip is not None
                and not segment.get("locked")
                and key_of(old_clip) != key_of(clip)
            )
            if replaced and not segment.get("locked"):
                clip["review_replacement_done"] = True
                if not _preference_matches(segment, *key_of(clip)):
                    segment["preferred_video_id"] = None
                    segment["preferred_scene_id"] = None
        if mark["marks"] or mark.get("comment") or mark["locked"]:
            new_marks.append(mark)
    from auto_amv.core.project_io import now

    updated = deepcopy(cuts)
    updated["applied_segments"] = deepcopy(updated["segments"])
    updated["pending"] = False
    updated["conflicts"] = []
    write_json(work / "edit_decision.json", plan)
    write_json(work / "cut_segments.json", updated)
    write_json(work / "project_materials.json", {"applied": load_scene_overrides(work)})
    if new_marks or (work / "review.json").exists():
        write_json(work / "review.json", {"job_id": job_id, "updated_at": now(), "clips": new_marks})
    return updated


def record_initial_cuts(work: Path, plan: dict[str, Any], duration: float) -> None:
    segments = segments_from_plan(plan, duration)
    for clip, segment in zip(plan.get("clips") or [], segments):
        clip["segment_id"] = segment["id"]
    path = work / "cut_segments.json"
    previous = read_json(path, {}) or {}
    write_json(
        path,
        {
            "revision": int(previous.get("revision") or 0) + 1,
            "segments": segments,
            "applied_segments": deepcopy(segments),
            "pending": False,
            "conflicts": [],
        },
    )
