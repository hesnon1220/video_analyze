from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from auto_amv.core.portable import read_text, replace_file
from auto_amv.pipeline.director import direct_edit
from auto_amv.pipeline.edit_schema import ALLOWED_TRANSITIONS, EditSchemaError, public_plan, validate_edit
from auto_amv.pipeline.overrides import (
    ALLOWED_SECTION_LABELS,
    apply_beat_overrides,
    apply_lyric_overrides,
    apply_scene_overrides,
    apply_section_overrides,
    fit_clip_speed,
    fit_plan_speeds,
    load_beat_overrides,
    load_lyric_overrides,
    load_scene_overrides,
    load_section_overrides,
    scene_catalog,
)
from auto_amv.pipeline.lyrics import lyric_position
from auto_amv.pipeline.lyric_data import metadata as lyric_metadata
from auto_amv.pipeline.refine import filled_beat_times, replace_clip, resize_clip
from auto_amv.pipeline.structure import section_at

ALLOWED_MARKS = {"keep", "replace", "timing", "lyric", "note"}
LONG_SECTIONS = {"intro", "outro", "inst", "bridge"}
MIN_SECTION_SEC = 0.4
_WRITE_LOCK = threading.Lock()


class ReviewError(ValueError):
    def __init__(self, message: str = "", conflicts: Optional[list[dict[str, Any]]] = None):
        super().__init__(message)
        self.conflicts = conflicts or []


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(read_text(path))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with _WRITE_LOCK:
        try:
            tmp.write_text(text, encoding="utf-8")
            replace_file(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)


def work_dir(job_dir: Path) -> Path:
    return job_dir / "work"


def load_plan(job_dir: Path) -> dict[str, Any]:
    plan = _read_json(work_dir(job_dir) / "edit_decision.json")
    if not isinstance(plan, dict) or not plan.get("clips"):
        raise ReviewError("找不到剪輯表，請先完成自動剪輯")
    return plan


def load_rhythm(job_dir: Path) -> dict[str, Any]:
    rhythm = _read_json(work_dir(job_dir) / "rhythm.json")
    if not isinstance(rhythm, dict):
        raise ReviewError("找不到節奏分析，請先完成自動剪輯")
    updated = apply_beat_overrides(rhythm, load_beat_overrides(work_dir(job_dir)))
    return apply_section_overrides(updated, load_section_overrides(work_dir(job_dir)))


def load_raw_videos(job_dir: Path) -> list[dict[str, Any]]:
    scenes = _read_json(work_dir(job_dir) / "scenes.json")
    if not isinstance(scenes, list) or not scenes:
        raise ReviewError("找不到鏡頭分析，請先完成自動剪輯")
    return scenes


def load_videos(job_dir: Path) -> list[dict[str, Any]]:
    return apply_scene_overrides(load_raw_videos(job_dir), load_scene_overrides(work_dir(job_dir)))


def load_lyrics(job_dir: Path) -> list[dict[str, Any]]:
    lyrics = _read_json(work_dir(job_dir) / "lyrics.json")
    raw = lyrics if isinstance(lyrics, list) else []
    return apply_lyric_overrides(raw, load_lyric_overrides(work_dir(job_dir)))


def load_review_marks(job_dir: Path, job_id: str) -> dict[str, Any]:
    payload = _read_json(work_dir(job_dir) / "review.json")
    if not isinstance(payload, dict):
        return {"job_id": job_id, "updated_at": None, "clips": []}
    clips = []
    for item in payload.get("clips") or []:
        if not isinstance(item, dict):
            continue
        clips.append(_clean_mark(item))
    return {
        "job_id": job_id,
        "updated_at": payload.get("updated_at"),
        "clips": clips,
    }


def locked_indexes(job_dir: Path) -> set[int]:
    marks = load_review_marks(job_dir, job_dir.name)
    return {int(item["index"]) for item in marks.get("clips") or [] if item.get("locked")}


def save_review_marks(
    job_dir: Path,
    job_id: str,
    incoming: dict[str, Any],
    clip_count: int,
    sync_cuts: bool = True,
) -> dict[str, Any]:
    clips = []
    seen: set[int] = set()
    for item in incoming.get("clips") or []:
        if not isinstance(item, dict) or item.get("index") is None:
            raise ReviewError("標記格式無效")
        cleaned = _clean_mark(item)
        index = int(cleaned["index"])
        if index < 0 or index >= clip_count:
            raise ReviewError("標記片段超出範圍")
        if index in seen:
            raise ReviewError("同一片段只能有一筆標記")
        seen.add(index)
        if cleaned["marks"] or cleaned["comment"] or cleaned["locked"]:
            clips.append(cleaned)
    payload = {"job_id": job_id, "updated_at": _now(), "clips": clips}
    _write_json(work_dir(job_dir) / "review.json", payload)
    plan_path = work_dir(job_dir) / "edit_decision.json"
    plan = _read_json(plan_path)
    if isinstance(plan, dict):
        requested = {int(item["index"]) for item in clips if "replace" in item["marks"]}
        changed = False
        for index, clip in enumerate(plan.get("clips") or []):
            if clip.get("review_replacement_done") and index not in requested:
                clip.pop("review_replacement_done", None)
                changed = True
        if changed:
            _write_json(plan_path, plan)
    if sync_cuts:
        from auto_amv.pipeline.project_edit import sync_marks_to_cuts

        sync_marks_to_cuts(job_dir)
    return payload


def load_public_review(job_dir: Path, job_id: str) -> dict[str, Any]:
    plan = load_plan(job_dir)
    raw_rhythm = _read_json(work_dir(job_dir) / "rhythm.json") or {}
    rhythm = load_rhythm(job_dir)
    raw_videos = load_raw_videos(job_dir)
    videos = load_videos(job_dir)
    lyrics = load_lyrics(job_dir)
    marks = load_review_marks(job_dir, job_id)
    beat_overrides = load_beat_overrides(work_dir(job_dir))
    duration = float(rhythm.get("duration") or plan.get("audio_duration") or 0.0)
    beat_interval = float(rhythm.get("beat_interval") or 0.0)
    if beat_interval <= 0 and rhythm.get("bpm"):
        beat_interval = 60.0 / float(rhythm["bpm"])
    mark_map = {int(item["index"]): item for item in marks.get("clips") or []}
    raw_catalog = _scene_bounds(raw_videos)
    catalog = _scene_bounds(videos)
    auto_beats = filled_beat_times(raw_rhythm if isinstance(raw_rhythm, dict) else rhythm, duration)
    manual_beats = [round(float(item), 3) for item in beat_overrides.get("manual_beat_times") or []]
    removed_beats = [round(float(item), 3) for item in beat_overrides.get("removed_beat_times") or []]
    override_beats = [round(float(item), 3) for item in beat_overrides.get("beat_times") or []]
    if override_beats:
        beat_times = override_beats
    else:
        kept_auto = [item for item in auto_beats if all(abs(item - gone) > 0.04 for gone in removed_beats)]
        beat_times = sorted(set(kept_auto + manual_beats))
    if not beat_times:
        beat_times = auto_beats
    clips = []
    for clip in public_plan(plan).get("clips") or []:
        index = int(clip.get("index") or 0)
        start = float(clip.get("timeline_start") or 0.0)
        end = float(clip.get("timeline_end") or start)
        mark = mark_map.get(index) or {}
        key = (str(clip.get("video_id") or ""), int(clip.get("scene_id") or 0))
        bounds = catalog.get(key) or {}
        origin = raw_catalog.get(key) or bounds
        section = section_at(rhythm.get("sections") or [], start) or {}
        clips.append(
            {
                **clip,
                "hold_beats": _hold_beats(end - start, beat_interval),
                "marks": mark.get("marks") or [],
                "comment": mark.get("comment") or "",
                "locked": bool(mark.get("locked")),
                "section": section.get("label") or clip.get("section"),
                "scene_start": bounds.get("start_time"),
                "scene_end": bounds.get("end_time"),
                "origin_scene_start": origin.get("start_time"),
                "origin_scene_end": origin.get("end_time"),
            }
        )
    payload = {
        "job_id": job_id,
        "bpm": rhythm.get("bpm") or plan.get("bpm"),
        "duration": duration,
        "beat_interval": round(beat_interval, 3) if beat_interval else None,
        "beat_times": beat_times,
        "auto_beat_times": auto_beats,
        "manual_beat_times": manual_beats,
        "removed_beat_times": removed_beats,
        "onset_times": [round(float(item), 3) for item in rhythm.get("onset_times") or []],
        "sections": [
            {"start": item.get("start"), "end": item.get("end"), "label": item.get("label")}
            for item in rhythm.get("sections") or []
        ],
        "clips": clips,
        "lyrics": [
            {
                **lyric_metadata(item),
                "start": item.get("start"),
                "end": item.get("end"),
                "text": item.get("text"),
                **lyric_position(item),
            }
            for item in lyrics
        ],
        "marks_updated_at": marks.get("updated_at"),
        "unused_scene_count": len(_unused_scenes(plan, videos)),
        "scene_overrides": load_scene_overrides(work_dir(job_dir)),
    }
    dumped = json.dumps(payload)
    if "video_path" in dumped or ":\\" in dumped or "/app/" in dumped:
        raise ReviewError("審核資料含有不該公開的路徑")
    return payload


def list_candidates(job_dir: Path, index: int) -> dict[str, Any]:
    plan = load_plan(job_dir)
    videos = load_videos(job_dir)
    clips = plan.get("clips") or []
    if index < 0 or index >= len(clips):
        raise ReviewError("片段超出範圍")
    current = clips[index]
    need = float(current["timeline_end"]) - float(current["timeline_start"])
    used = {(str(clip["video_id"]), int(clip["scene_id"])) for clip in clips}
    current_key = (str(current["video_id"]), int(current["scene_id"]))
    items = []
    for scene in _unused_scenes(plan, videos):
        key = (scene["video_id"], int(scene["scene_id"]))
        if key in used and key != current_key:
            continue
        if scene["duration"] + 0.05 < need * 0.85:
            continue
        items.append(
            {
                "video_id": scene["video_id"],
                "scene_id": scene["scene_id"],
                "duration": round(scene["duration"], 3),
                "caption": scene.get("caption") or "",
                "shot_scale": scene.get("shot_scale") or "",
            }
        )
    items.sort(key=lambda item: (-float(item["duration"]), item["video_id"], int(item["scene_id"])))
    return {"index": index, "need": round(need, 3), "candidates": items[:80]}


def preview_review_plan(
    job_dir: Path,
    incoming: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
    draft: bool = False,
) -> dict[str, Any]:
    plan = load_plan(job_dir)
    rhythm = load_rhythm(job_dir)
    videos = load_videos(job_dir)
    if draft:
        from auto_amv.pipeline.draft_edit import apply_draft_edits

        updated = apply_draft_edits(
            plan,
            videos,
            rhythm,
            incoming.get("clips") or [],
            locked=locked_indexes(job_dir),
            raw_videos=load_raw_videos(job_dir),
        )
        return {
            "ok": True,
            "draft": True,
            "clip_count": len(updated.get("clips") or []),
            "clips": public_plan(updated).get("clips") or [],
        }
    updated = apply_review_edits(
        plan,
        videos,
        rhythm,
        incoming,
        config=config,
        locked=locked_indexes(job_dir),
    )
    return {
        "ok": True,
        "clip_count": updated.get("clip_count"),
        "clips": public_plan(updated).get("clips") or [],
    }


def commit_review_plan(
    job_dir: Path,
    incoming: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    plan = load_plan(job_dir)
    rhythm = load_rhythm(job_dir)
    videos = load_videos(job_dir)
    updated = apply_review_edits(
        plan,
        videos,
        rhythm,
        incoming,
        config=config,
        locked=locked_indexes(job_dir),
    )
    work = work_dir(job_dir)
    current_path = work / "edit_decision.json"
    backup_path = work / "edit_decision.review.bak.json"
    if current_path.exists() and not backup_path.exists():
        backup_path.write_text(current_path.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(current_path, updated)
    return updated


def restore_review_backup(job_dir: Path) -> None:
    work = work_dir(job_dir)
    backup_path = work / "edit_decision.review.bak.json"
    current_path = work / "edit_decision.json"
    if backup_path.exists():
        current_path.write_text(backup_path.read_text(encoding="utf-8"), encoding="utf-8")
        backup_path.unlink(missing_ok=True)


def clear_review_backup(job_dir: Path) -> None:
    backup = work_dir(job_dir) / "edit_decision.review.bak.json"
    backup.unlink(missing_ok=True)


def apply_review_edits(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    incoming: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
    locked: Optional[set[int]] = None,
) -> dict[str, Any]:
    updated = json.loads(json.dumps(plan))
    edits = incoming.get("clips") or []
    if not isinstance(edits, list):
        raise ReviewError("剪輯修改格式無效")
    frozen = locked or set()
    clip_count = len(updated.get("clips") or [])
    preferred: set[int] = set()
    try:
        for item in edits:
            if not isinstance(item, dict) or item.get("index") is None:
                raise ReviewError("剪輯修改缺少片段編號")
            index = int(item["index"])
            changing = item.get("timeline_end") is not None or (
                item.get("video_id") is not None and item.get("scene_id") is not None
            )
            if changing and index in frozen:
                raise ReviewError("這段已鎖定，不能改")
            if item.get("timeline_end") is not None:
                if index + 1 < clip_count and (index + 1) in frozen:
                    raise ReviewError("下一段已鎖定，不能改這個切點")
                updated = resize_clip(updated, rhythm, index, float(item["timeline_end"]))
            if item.get("video_id") is not None and item.get("scene_id") is not None:
                updated = replace_clip(
                    updated,
                    videos,
                    index,
                    str(item["video_id"]),
                    int(item["scene_id"]),
                    config=config,
                )
            clips = [dict(clip) for clip in updated.get("clips") or []]
            if index < 0 or index >= len(clips):
                raise ReviewError("片段超出範圍")
            clip = dict(clips[index])
            trimmed = False
            if item.get("source_start") is not None:
                clip["source_start"] = float(item["source_start"])
                trimmed = True
            if item.get("source_duration") is not None:
                clip["source_duration"] = float(item["source_duration"])
                trimmed = True
            elif item.get("source_end") is not None:
                clip["source_duration"] = float(item["source_end"]) - float(clip.get("source_start") or 0.0)
                trimmed = True
            if item.get("transition") is not None:
                transition = str(item.get("transition") or "cut").strip().lower() or "cut"
                if transition not in ALLOWED_TRANSITIONS:
                    raise ReviewError("不支援的轉場")
                clip["transition"] = transition
            clips[index] = clip
            updated["clips"] = clips
            if trimmed:
                preferred.add(index)
        duration = float(rhythm.get("duration") or updated.get("audio_duration") or 0.0)
        from auto_amv.pipeline.draft_edit import conflict, conflict_message, location
        from auto_amv.pipeline.overrides import ClipFitError, handle_seconds

        try:
            updated = fit_plan_speeds(updated, videos, config=config, prefer_indexes=preferred)
        except ClipFitError as exc:
            conflicts = []
            current_clips = updated.get("clips") or []
            catalog = scene_catalog(videos)
            for error in exc.errors:
                index = int(error["index"])
                clip = error["clip"]
                message = _public_schema_error(str(error["message"]))
                scene = catalog.get((str(clip.get("video_id")), int(clip.get("scene_id") or 0)))
                if scene is not None:
                    head, tail = handle_seconds(current_clips, index, config)
                    need = float(clip["timeline_end"]) - float(clip["timeline_start"])
                    available = float(scene["end_time"]) - float(scene["start_time"])
                    message += f"（片段 {need:.2f} 秒"
                    if head or tail:
                        message += f"，轉場另需 {head + tail:.2f} 秒"
                    message += f"，素材共 {available:.2f} 秒）"
                conflicts.append(conflict(index, clip, message))
            raise ReviewError(conflict_message(conflicts, "部分片段無法套用"), conflicts) from exc
        except ValueError as exc:
            raise ReviewError(_public_schema_error(str(exc))) from exc
        validated = validate_edit(updated, videos, duration)
        _assert_hold_ranges(validated, config)
        _assert_continuous(validated, duration)
        return validated
    except EditSchemaError as exc:
        from auto_amv.pipeline.draft_edit import conflict, location

        message = _public_schema_error(str(exc))
        index = getattr(exc, "index", None)
        current_clips = updated.get("clips") or []
        if isinstance(index, int) and 0 <= index < len(current_clips):
            clip = current_clips[index]
            raise ReviewError(f"{location(index, clip)}：{message}", [conflict(index, clip, message)]) from exc
        raise ReviewError(message) from exc


def public_review_error(exc: Exception) -> str:
    text = str(exc or "").strip()
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return text
    return _public_schema_error(text)


def _clean_mark(item: dict[str, Any]) -> dict[str, Any]:
    marks = []
    for mark in item.get("marks") or []:
        name = str(mark).strip().lower()
        if name not in ALLOWED_MARKS:
            raise ReviewError("不支援的標記")
        if name not in marks:
            marks.append(name)
    comment = str(item.get("comment") or "").strip()
    if len(comment) > 200:
        raise ReviewError("註解請縮到 200 字以內")
    return {
        "index": int(item["index"]),
        "marks": marks,
        "comment": comment,
        "locked": bool(item.get("locked")),
    }


def _hold_beats(length: float, beat_interval: float) -> Optional[float]:
    if beat_interval <= 0:
        return None
    return round(length / beat_interval, 2)


def _unused_scenes(plan: dict[str, Any], videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    used = {(str(clip.get("video_id")), int(clip.get("scene_id") or 0)) for clip in plan.get("clips") or []}
    items = []
    for video in videos:
        video_id = str(video.get("id") or "")
        for scene in video.get("scenes") or []:
            if (
                scene.get("interstitial")
                or scene.get("has_text")
                or scene.get("static")
                or scene.get("material_status") == "excluded"
            ):
                continue
            key = (video_id, int(scene.get("id") or 0))
            if key in used:
                continue
            start = float(scene.get("start_time") or 0.0)
            end = float(scene.get("end_time") or start)
            items.append(
                {
                    "video_id": video_id,
                    "scene_id": int(scene.get("id") or 0),
                    "duration": float(scene.get("duration") or (end - start)),
                    "caption": scene.get("caption") or "",
                    "shot_scale": scene.get("shot_scale") or "",
                }
            )
    return items


def _assert_continuous(plan: dict[str, Any], duration: float) -> None:
    clips = plan.get("clips") or []
    if not clips:
        raise ReviewError("剪輯表沒有片段")
    if abs(float(clips[0]["timeline_start"])) > 0.05:
        raise ReviewError("成片必須從歌曲開頭開始")
    for previous, current in zip(clips, clips[1:]):
        if abs(float(previous["timeline_end"]) - float(current["timeline_start"])) > 0.05:
            raise ReviewError("片段之間不能留下空隙或重疊")
    if duration and abs(float(clips[-1]["timeline_end"]) - duration) > 0.08:
        raise ReviewError("成片總長必須對齊歌曲")


def _assert_hold_ranges(plan: dict[str, Any], config: Optional[dict[str, Any]]) -> None:
    editing = (config or {}).get("editing") or {}
    max_hold = max(8.0, float(editing.get("hold_max_sec") or 8.0))
    from auto_amv.pipeline.draft_edit import conflict, location

    for index, clip in enumerate(plan.get("clips") or []):
        length = float(clip["timeline_end"]) - float(clip["timeline_start"])
        if length < 0.8:
            message = "片段短於 0.8 秒"
            raise ReviewError(f"{location(index, clip)}：{message}", [conflict(index, clip, message)])
        section = str(clip.get("section") or "")
        if section not in LONG_SECTIONS and length > max_hold + 0.05:
            message = "一般鏡頭不能超過停留上限"
            raise ReviewError(f"{location(index, clip)}：{message}", [conflict(index, clip, message)])


def _public_schema_error(text: str) -> str:
    lowered = (text or "").lower()
    mapping = (
        ("reuses a previously selected scene", "同一鏡頭預設只能用一次"),
        ("repeats a previously selected shot", "這個畫面和已選鏡頭太像"),
        ("reuses a continuous scene", "同一場連續戲不能拆開再用"),
        ("unknown scene", "找不到這個來源鏡頭"),
        ("too short", "調整後的片段太短"),
        ("outside the selected scene", "來源長度不夠覆蓋這一段"),
        ("exceeds audio duration", "切點超出歌曲長度"),
        ("interstitial", "過場或字卡不能當正片"),
        ("on-screen text", "畫面文字太多，不適合當正片"),
        ("static scene", "這個鏡頭動作太小"),
        ("out of range", "片段超出範圍"),
        ("playback rate", "變速超出 85% 到 110%"),
        ("speed range", "來源長度不夠，請換畫面"),
    )
    for needle, message in mapping:
        if needle in lowered:
            return message
    return "剪輯表未通過驗證"


def _scene_bounds(videos: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, float]]:
    catalog: dict[tuple[str, int], dict[str, float]] = {}
    for video in videos:
        video_id = str(video.get("id") or "")
        for scene in video.get("scenes") or []:
            start = float(scene.get("start_time") or 0.0)
            end = float(scene.get("end_time") or start)
            catalog[(video_id, int(scene.get("id") or 0))] = {"start_time": start, "end_time": end}
    return catalog


def _write_plan(job_dir: Path, updated: dict[str, Any]) -> None:
    work = work_dir(job_dir)
    current_path = work / "edit_decision.json"
    backup_path = work / "edit_decision.review.bak.json"
    if current_path.exists() and not backup_path.exists():
        backup_path.write_text(current_path.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(current_path, updated)


def save_review_scenes(job_dir: Path, job_id: str, incoming: dict[str, Any], config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    plan = load_plan(job_dir)
    raw_videos = load_raw_videos(job_dir)
    origin = _scene_bounds(raw_videos)
    current_overrides = {
        (item["video_id"], int(item["scene_id"])): dict(item) for item in load_scene_overrides(work_dir(job_dir))
    }
    clips = [dict(item) for item in plan.get("clips") or []]
    preferred: set[int] = set()
    for item in incoming.get("scenes") or []:
        if not isinstance(item, dict):
            raise ReviewError("場景裁切格式無效")
        key = (str(item.get("video_id") or ""), int(item.get("scene_id") or 0))
        bounds = origin.get(key)
        if bounds is None:
            raise ReviewError("找不到這個來源鏡頭")
        start = max(bounds["start_time"], float(item.get("start_time") or bounds["start_time"]))
        end = min(bounds["end_time"], float(item.get("end_time") or bounds["end_time"]))
        if end - start < 0.4:
            raise ReviewError("裁切後的鏡頭太短")
        retained = {
            field: value
            for field, value in (current_overrides.get(key) or {}).items()
            if field in {"status", "note"}
        }
        current_overrides[key] = {
            **retained,
            "video_id": key[0],
            "scene_id": key[1],
            "start_time": round(start, 3),
            "end_time": round(end, 3),
        }
    for item in incoming.get("clips") or []:
        if not isinstance(item, dict) or item.get("index") is None:
            raise ReviewError("來源裁切缺少片段編號")
        index = int(item["index"])
        if index < 0 or index >= len(clips):
            raise ReviewError("片段超出範圍")
        clip = clips[index]
        key = (str(clip.get("video_id") or ""), int(clip.get("scene_id") or 0))
        bounds = origin.get(key)
        if bounds is None:
            raise ReviewError("找不到這個來源鏡頭")
        source_start = float(item.get("source_start") if item.get("source_start") is not None else clip.get("source_start") or 0.0)
        if item.get("source_end") is not None:
            source_end = float(item["source_end"])
        elif item.get("source_duration") is not None:
            source_end = source_start + float(item["source_duration"])
        else:
            source_end = source_start + float(clip.get("source_duration") or 0.0)
        source_start = max(bounds["start_time"], source_start)
        source_end = min(bounds["end_time"], source_end)
        if source_end - source_start < 0.2:
            raise ReviewError("裁切後的來源太短")
        previous_start = float(clip["source_start"]) if clip.get("source_start") is not None else source_start
        previous_end = previous_start + float(clip.get("source_duration") or 0.0)
        override = current_overrides.get(key) or {
            "video_id": key[0],
            "scene_id": key[1],
            "start_time": bounds["start_time"],
            "end_time": bounds["end_time"],
        }
        if source_start > previous_start + 0.02:
            override["start_time"] = round(max(float(override["start_time"]), source_start), 3)
        if source_end < previous_end - 0.02:
            override["end_time"] = round(min(float(override["end_time"]), source_end), 3)
        if float(override["end_time"]) - float(override["start_time"]) < 0.4:
            raise ReviewError("裁切後的鏡頭太短")
        current_overrides[key] = override
        clip["source_start"] = round(source_start, 3)
        clip["source_duration"] = round(source_end - source_start, 3)
        clips[index] = clip
        preferred.add(index)
    payload = {
        "job_id": job_id,
        "scenes": sorted(current_overrides.values(), key=lambda item: (item["video_id"], int(item["scene_id"]))),
    }
    _write_json(work_dir(job_dir) / "scene_overrides.json", payload)
    videos = apply_scene_overrides(raw_videos, payload["scenes"])
    updated = dict(plan)
    updated["clips"] = clips
    rhythm = load_rhythm(job_dir)
    duration = float(rhythm.get("duration") or updated.get("audio_duration") or 0.0)
    try:
        updated = fit_plan_speeds(updated, videos, config=config, prefer_indexes=preferred)
        validated = validate_edit(updated, videos, duration)
        _assert_hold_ranges(validated, config)
        _assert_continuous(validated, duration)
    except (EditSchemaError, ValueError) as exc:
        raise ReviewError(_public_schema_error(str(exc)) if not any("\u4e00" <= char <= "\u9fff" for char in str(exc)) else str(exc)) from exc
    _write_plan(job_dir, validated)
    if (work_dir(job_dir) / "project_materials.json").exists():
        _write_json(work_dir(job_dir) / "project_materials.json", {"applied": payload["scenes"]})
    return validated


def _clean_beat_stamps(stamps: Any, duration: float) -> list[float]:
    if not isinstance(stamps, list):
        raise ReviewError("拍點格式無效")
    cleaned: list[float] = []
    for item in stamps:
        stamp = round(float(item), 3)
        if stamp <= 0.04 or (duration and stamp >= duration - 0.04):
            continue
        if duration and (stamp < 0 or stamp > duration):
            raise ReviewError("拍點超出歌曲長度")
        if all(abs(stamp - existing) > 0.04 for existing in cleaned):
            cleaned.append(stamp)
    cleaned.sort()
    return cleaned


def _near_any(stamp: float, values: list[float], gap: float = 0.04) -> bool:
    return any(abs(stamp - item) <= gap for item in values)


def save_review_beats(job_dir: Path, job_id: str, incoming: dict[str, Any]) -> dict[str, Any]:
    raw_rhythm = _read_json(work_dir(job_dir) / "rhythm.json")
    if not isinstance(raw_rhythm, dict):
        raise ReviewError("找不到節奏分析，請先完成自動剪輯")
    duration = float(raw_rhythm.get("duration") or 0.0)
    auto_beats = filled_beat_times(raw_rhythm, duration)
    previous = load_beat_overrides(work_dir(job_dir))
    provided = incoming.get("beat_times") or []
    manuals = incoming.get("manual_beat_times")
    if provided:
        beat_times = _clean_beat_stamps(provided, duration)
        manual = [item for item in beat_times if not _near_any(item, auto_beats)]
        removed = [item for item in auto_beats if not _near_any(item, beat_times)]
    else:
        if manuals is None:
            manuals = []
        manual = _clean_beat_stamps(manuals, duration)
        manual = [item for item in manual if not _near_any(item, auto_beats)]
        removed = [round(float(item), 3) for item in previous.get("removed_beat_times") or []]
        kept_auto = [item for item in auto_beats if not _near_any(item, removed)]
        beat_times = sorted(set(kept_auto + manual))
    payload = {
        "job_id": job_id,
        "auto_beat_times": auto_beats,
        "manual_beat_times": manual,
        "removed_beat_times": removed,
        "beat_times": beat_times,
    }
    _write_json(work_dir(job_dir) / "beat_overrides.json", payload)
    return payload


def _normalize_sections(sections: Any, duration: float) -> list[dict[str, Any]]:
    if not isinstance(sections, list) or not sections:
        raise ReviewError("段落格式無效")
    cleaned = []
    for item in sections:
        if not isinstance(item, dict):
            raise ReviewError("段落格式無效")
        label = str(item.get("label") or "verse")
        if label not in ALLOWED_SECTION_LABELS:
            raise ReviewError("段落類型無效")
        start = max(0.0, float(item.get("start") or 0.0))
        end = float(item.get("end") or start)
        if duration:
            start = min(start, duration)
            end = min(max(end, start), duration)
        if end - start < MIN_SECTION_SEC:
            raise ReviewError("段落太短")
        cleaned.append({"start": start, "end": end, "label": label})
    cleaned.sort(key=lambda item: item["start"])
    cleaned[0]["start"] = 0.0
    if duration:
        cleaned[-1]["end"] = duration
    for index in range(1, len(cleaned)):
        previous = cleaned[index - 1]
        current = cleaned[index]
        boundary = round((previous["end"] + current["start"]) / 2, 3)
        if boundary - previous["start"] < MIN_SECTION_SEC or current["end"] - boundary < MIN_SECTION_SEC:
            raise ReviewError("段落範圍重疊或留空")
        previous["end"] = boundary
        current["start"] = boundary
    for item in cleaned:
        item["start"] = round(float(item["start"]), 3)
        item["end"] = round(float(item["end"]), 3)
    return cleaned


def save_review_lyrics(job_dir: Path, job_id: str, incoming: dict[str, Any]) -> dict[str, Any]:
    raw = _read_json(work_dir(job_dir) / "lyrics.json")
    original = raw if isinstance(raw, list) else []
    current_lyrics = load_lyrics(job_dir)
    existing_override = _read_json(work_dir(job_dir) / "lyric_overrides.json")
    replace = bool(isinstance(existing_override, dict) and existing_override.get("replace"))
    if replace:
        original = current_lyrics
    incoming_lyrics = incoming.get("lyrics")
    if not isinstance(incoming_lyrics, list):
        raise ReviewError("歌詞格式無效")
    duration = 0.0
    raw_rhythm = _read_json(work_dir(job_dir) / "rhythm.json")
    if isinstance(raw_rhythm, dict):
        duration = float(raw_rhythm.get("duration") or 0.0)
    cleaned = []
    for index, item in enumerate(incoming_lyrics):
        if not isinstance(item, dict):
            raise ReviewError("歌詞格式無效")
        start = max(0.0, float(item.get("start") or 0.0))
        end = float(item.get("end") or start)
        if duration:
            start = min(start, duration)
            end = min(max(end, start + 0.2), duration)
        if end - start < 0.2:
            raise ReviewError("歌詞太短")
        text = str(item.get("text") or "")
        if not text and index < len(original) and isinstance(original[index], dict):
            text = str(original[index].get("text") or "")
        line: dict[str, Any] = {"start": round(start, 3), "end": round(end, 3), "text": text}
        from auto_amv.pipeline.lyric_data import clean_metadata, metadata, retime_words

        previous: dict[str, Any] = {}
        if item.get("id") is not None:
            previous = next(
                (value for value in current_lyrics if isinstance(value, dict) and value.get("id") == item.get("id")),
                {},
            )
        elif index < len(current_lyrics) and isinstance(current_lyrics[index], dict):
            previous = current_lyrics[index]
            if str(previous.get("text") or "") != text:
                same = next(
                    (value for value in current_lyrics if isinstance(value, dict) and str(value.get("text") or "") == text),
                    None,
                )
                if same is not None:
                    previous = same
        preserved = metadata(previous)
        if preserved.get("words"):
            if str(previous.get("text") or "") == text:
                preserved["words"] = retime_words(previous, line["start"], line["end"])
            else:
                preserved.pop("words", None)
        try:
            incoming_metadata = clean_metadata(item)
        except ValueError as exc:
            raise ReviewError(str(exc)) from exc
        if "words" in incoming_metadata:
            words = incoming_metadata["words"]
            if words and "".join(word["text"] for word in words) != text:
                incoming_metadata.pop("words")
                preserved.pop("words", None)
            elif words:
                outside = any(
                    word["start"] < line["start"] - 0.01 or word["end"] > line["end"] + 0.01
                    for word in words
                )
                previous_words = previous.get("words") or []
                if outside or (previous_words and words == previous_words):
                    if previous and str(previous.get("text") or "") == text:
                        incoming_metadata["words"] = retime_words(
                            {**previous, "words": words}, line["start"], line["end"]
                        )
        preserved.update(incoming_metadata)
        line.update(preserved)
        if preserved:
            replace = True
        if "x" in item or "y" in item:
            x, y = item.get("x"), item.get("y")
            if x is not None or y is not None:
                position = lyric_position(item)
                if not position or not (0 <= float(x) <= 1 and 0 <= float(y) <= 1):
                    raise ReviewError(f"第 {index + 1} 句歌詞的畫面位置無效")
                line.update(position)
        cleaned.append(line)
    payload: dict[str, Any] = {"job_id": job_id, "lyrics": cleaned}
    if replace:
        payload["replace"] = True
    _write_json(work_dir(job_dir) / "lyric_overrides.json", payload)
    return payload


def save_review_sections(job_dir: Path, job_id: str, incoming: dict[str, Any]) -> dict[str, Any]:
    raw_rhythm = _read_json(work_dir(job_dir) / "rhythm.json")
    if not isinstance(raw_rhythm, dict):
        raise ReviewError("找不到節奏分析，請先完成自動剪輯")
    duration = float(raw_rhythm.get("duration") or 0.0)
    sections = _normalize_sections(incoming.get("sections") or [], duration)
    payload = {"job_id": job_id, "sections": sections}
    _write_json(work_dir(job_dir) / "section_overrides.json", payload)
    return payload


def replan_review(job_dir: Path, config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    previous = load_plan(job_dir)
    videos = load_videos(job_dir)
    rhythm = load_rhythm(job_dir)
    lyrics = load_lyrics(job_dir)
    locked = locked_indexes(job_dir)
    runtime_config = dict(config or {})
    # Planning reads stored vectors only; lyric lines without one use the basic matching.
    runtime_config["runtime"] = {**(runtime_config.get("runtime") or {}), "work_dir": str(work_dir(job_dir))}
    runtime_config["review"] = {
        "clips": load_review_marks(job_dir, job_dir.name).get("clips") or [],
        "locked": sorted(locked),
    }
    try:
        planned = direct_edit(videos, rhythm, runtime_config, lyrics=lyrics, allow_llm=False)
    except (EditSchemaError, ValueError) as exc:
        raise ReviewError(_public_schema_error(str(exc))) from exc
    clips = [dict(item) for item in planned.get("clips") or []]
    previous_clips = previous.get("clips") or []
    if locked and len(clips) != len(previous_clips):
        raise ReviewError("鎖定片段與新拍點衝突，請先解鎖")
    for index in locked:
        if index < 0 or index >= len(previous_clips) or index >= len(clips):
            raise ReviewError("鎖定片段與新拍點衝突，請先解鎖")
        clips[index] = dict(previous_clips[index])
    planned["clips"] = clips
    planned = _replace_unfit_clips(planned, videos, runtime_config, locked)
    duration = float(rhythm.get("duration") or planned.get("audio_duration") or 0.0)
    try:
        planned = fit_plan_speeds(planned, videos, config=runtime_config)
        validated = validate_edit(planned, videos, duration)
        _assert_hold_ranges(validated, runtime_config)
        _assert_continuous(validated, duration)
    except (EditSchemaError, ValueError, ReviewError) as exc:
        if isinstance(exc, ReviewError):
            raise
        raise ReviewError(_public_schema_error(str(exc))) from exc
    _write_plan(job_dir, validated)
    return validated


def _replace_unfit_clips(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    config: Optional[dict[str, Any]],
    locked: set[int],
) -> dict[str, Any]:
    updated = dict(plan)
    clips = [dict(item) for item in updated.get("clips") or []]
    catalog = scene_catalog(videos)
    used = {(str(clip.get("video_id")), int(clip.get("scene_id") or 0)) for clip in clips}
    unused = _unused_scenes({"clips": clips}, videos)
    unused.sort(key=lambda item: -float(item["duration"]))
    for index, clip in enumerate(clips):
        key = (str(clip.get("video_id")), int(clip.get("scene_id") or 0))
        scene = catalog.get(key)
        try:
            if scene is None:
                raise ValueError("unknown scene")
            fit_clip_speed(clip, clips, index, scene, config=config)
            continue
        except ValueError:
            pass
        if index in locked:
            raise ReviewError("鎖定片段來源長度不夠，請先解鎖")
        need = float(clip["timeline_end"]) - float(clip["timeline_start"])
        replacement = None
        for candidate in unused:
            candidate_key = (candidate["video_id"], int(candidate["scene_id"]))
            if candidate_key in used:
                continue
            if float(candidate["duration"]) + 0.05 < need * 0.85:
                continue
            replacement = candidate
            break
        if replacement is None:
            raise ReviewError("來源長度不夠，請換畫面")
        used.discard(key)
        used.add((replacement["video_id"], int(replacement["scene_id"])))
        replaced = replace_clip(
            {**updated, "clips": clips},
            videos,
            index,
            replacement["video_id"],
            int(replacement["scene_id"]),
            config=config,
        )
        clips = [dict(item) for item in replaced.get("clips") or []]
        unused = [
            item
            for item in unused
            if not (item["video_id"] == replacement["video_id"] and int(item["scene_id"]) == int(replacement["scene_id"]))
        ]
    updated["clips"] = clips
    return updated

