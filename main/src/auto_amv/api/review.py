from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from auto_amv.pipeline.edit_schema import EditSchemaError, public_plan, validate_edit
from auto_amv.pipeline.refine import filled_beat_times, replace_clip, resize_clip

ALLOWED_MARKS = {"keep", "replace", "timing", "lyric", "note"}
LONG_SECTIONS = {"intro", "outro", "inst", "bridge"}
_WRITE_LOCK = threading.Lock()


class ReviewError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with _WRITE_LOCK:
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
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
    return rhythm


def load_videos(job_dir: Path) -> list[dict[str, Any]]:
    scenes = _read_json(work_dir(job_dir) / "scenes.json")
    if not isinstance(scenes, list) or not scenes:
        raise ReviewError("找不到鏡頭分析，請先完成自動剪輯")
    return scenes


def load_lyrics(job_dir: Path) -> list[dict[str, Any]]:
    lyrics = _read_json(work_dir(job_dir) / "lyrics.json")
    return lyrics if isinstance(lyrics, list) else []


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


def save_review_marks(job_dir: Path, job_id: str, incoming: dict[str, Any], clip_count: int) -> dict[str, Any]:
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
    return payload


def load_public_review(job_dir: Path, job_id: str) -> dict[str, Any]:
    plan = load_plan(job_dir)
    rhythm = load_rhythm(job_dir)
    videos = load_videos(job_dir)
    lyrics = load_lyrics(job_dir)
    marks = load_review_marks(job_dir, job_id)
    duration = float(rhythm.get("duration") or plan.get("audio_duration") or 0.0)
    beat_interval = float(rhythm.get("beat_interval") or 0.0)
    if beat_interval <= 0 and rhythm.get("bpm"):
        beat_interval = 60.0 / float(rhythm["bpm"])
    mark_map = {int(item["index"]): item for item in marks.get("clips") or []}
    clips = []
    for clip in public_plan(plan).get("clips") or []:
        index = int(clip.get("index") or 0)
        start = float(clip.get("timeline_start") or 0.0)
        end = float(clip.get("timeline_end") or start)
        mark = mark_map.get(index) or {}
        clips.append(
            {
                **clip,
                "hold_beats": _hold_beats(end - start, beat_interval),
                "marks": mark.get("marks") or [],
                "comment": mark.get("comment") or "",
                "locked": bool(mark.get("locked")),
            }
        )
    payload = {
        "job_id": job_id,
        "bpm": rhythm.get("bpm") or plan.get("bpm"),
        "duration": duration,
        "beat_interval": round(beat_interval, 3) if beat_interval else None,
        "beat_times": filled_beat_times(rhythm, duration),
        "onset_times": [round(float(item), 3) for item in rhythm.get("onset_times") or []],
        "sections": [
            {"start": item.get("start"), "end": item.get("end"), "label": item.get("label")}
            for item in rhythm.get("sections") or []
        ],
        "clips": clips,
        "lyrics": [
            {"start": item.get("start"), "end": item.get("end"), "text": item.get("text")}
            for item in lyrics
        ],
        "marks_updated_at": marks.get("updated_at"),
        "unused_scene_count": len(_unused_scenes(plan, videos)),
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
        if scene["duration"] + 0.05 < need:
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
                )
        duration = float(rhythm.get("duration") or updated.get("audio_duration") or 0.0)
        validated = validate_edit(updated, videos, duration)
        _assert_hold_ranges(validated, config)
        _assert_continuous(validated, duration)
        return validated
    except EditSchemaError as exc:
        raise ReviewError(_public_schema_error(str(exc))) from exc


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
            if scene.get("interstitial") or scene.get("has_text") or scene.get("static"):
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
    for clip in plan.get("clips") or []:
        length = float(clip["timeline_end"]) - float(clip["timeline_start"])
        if length < 0.8:
            raise ReviewError("片段短於 0.8 秒")
        section = str(clip.get("section") or "")
        if section not in LONG_SECTIONS and length > max_hold + 0.05:
            raise ReviewError("一般鏡頭不能超過停留上限")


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
    )
    for needle, message in mapping:
        if needle in lowered:
            return message
    return "剪輯表未通過驗證"
