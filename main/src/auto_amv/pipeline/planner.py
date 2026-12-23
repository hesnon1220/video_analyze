from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2

from auto_amv.pipeline.similarity import scenes_are_duplicate
from auto_amv.pipeline.structure import section_at
from auto_amv.pipeline.textcheck import frame_has_text
from auto_amv.pipeline.vectors import cosine_similarity


def build_beat_segments(rhythm: dict[str, Any], config: dict[str, Any]) -> list[dict[str, float]]:
    duration = float(rhythm.get("duration") or 0.0)
    if duration <= 0:
        raise ValueError("audio duration must be positive")

    editing = config.get("editing", {})
    rhythm_cfg = config.get("rhythm", {})
    min_clip = float(editing.get("min_clip_length", 1.0))
    max_clip = float(editing.get("max_clip_length", 4.0))
    beats_per_cut = max(1, int(rhythm_cfg.get("beats_per_cut", 4)))
    beat_times = [float(item) for item in rhythm.get("beat_times") or [] if 0 <= float(item) <= duration]
    onset_times = [float(item) for item in rhythm.get("onset_times") or [] if 0 <= float(item) <= duration]
    energy_curve = rhythm.get("energy_curve") or []
    mean_energy = _mean_curve(energy_curve)
    sections = rhythm.get("sections") or []

    cuts = [0.0]
    if beat_times:
        last_cut_index = -beats_per_cut
        for index, beat in enumerate(beat_times):
            stride = _cut_stride(beats_per_cut, beat, energy_curve, mean_energy, sections)
            if energy_curve and mean_energy:
                if index - last_cut_index < stride:
                    continue
            elif index % beats_per_cut != 0:
                continue
            snapped = _snap_to_onset(beat, onset_times)
            if snapped - cuts[-1] >= min_clip:
                cuts.append(snapped)
                last_cut_index = index
    else:
        cursor = min_clip
        while cursor < duration - min_clip:
            cuts.append(cursor)
            cursor += min(max_clip, 2.0)

    if duration - cuts[-1] < min_clip and len(cuts) > 1:
        cuts.pop()
    cuts.append(duration)

    anchors = sorted({round(item, 3) for item in beat_times + onset_times})
    segments: list[dict[str, float]] = []
    for start, end in zip(cuts, cuts[1:]):
        cursor = start
        while end - cursor > max_clip + 0.05:
            limit = cursor + max_clip
            candidates = [
                item
                for item in anchors
                if cursor + min_clip - 1e-6 <= item <= limit + 1e-6 and item <= end - min_clip + 1e-6
            ]
            if not candidates:
                break
            nxt = max(candidates)
            if nxt <= cursor + 0.05:
                break
            segments.append({"start": round(cursor, 3), "end": round(nxt, 3)})
            cursor = nxt
        if end - cursor >= 0.2:
            segments.append({"start": round(cursor, 3), "end": round(end, 3)})
    if not segments:
        segments.append({"start": 0.0, "end": round(duration, 3)})
    return segments


def plan_edit(
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    config: dict[str, Any],
    lyrics: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    segments = build_beat_segments(rhythm, config)
    sections = rhythm.get("sections") or []
    lyric_lines = lyrics or []
    pool: list[dict[str, Any]] = []
    for video in videos:
        video_duration = float((video.get("info") or {}).get("duration") or 0.0)
        scenes = video.get("scenes") or []
        if not video_duration and scenes:
            video_duration = float(scenes[-1]["end_time"])
        window = video.get("content_window") or {}
        window_start = float(window.get("start") or 0.0)
        window_end = float(window.get("end") or video_duration or 0.0)
        for scene in scenes:
            if scene.get("interstitial") or scene.get("has_text") or scene.get("static"):
                continue
            pool.append(
                {
                    "video_id": video["id"],
                    "video_path": video["path"],
                    "video_duration": video_duration,
                    "scene_id": scene["id"],
                    "scene_start": float(scene["start_time"]),
                    "scene_end": float(scene["end_time"]),
                    "scene_duration": float(scene["duration"]),
                    "visual_score": float(scene.get("visual_score") or 0.5),
                    "character_score": float(scene.get("character_score") or 0.0),
                    "motion": float(scene.get("motion") or 0.0),
                    "shot_scale": str(scene.get("shot_scale") or "medium"),
                    "mood": str(scene.get("mood") or "calm"),
                    "caption": str(scene.get("caption") or ""),
                    "signature": scene.get("signature"),
                    "scene_group": scene.get("scene_group"),
                    "vector": scene.get("vector"),
                    "window_start": window_start,
                    "window_end": window_end if window_end > 0 else video_duration,
                    "id": scene["id"],
                }
            )
    if not pool:
        raise ValueError("no scenes available for editing")

    allow_reuse = bool(config.get("editing", {}).get("allow_reuse", False))
    reuse_penalty = float(config.get("editing", {}).get("reuse_penalty", 0.35))
    visual_weight = float(config.get("editing", {}).get("visual_weight", 0.45))
    character_weight = float(config.get("editing", {}).get("character_weight", 0.0))
    remain = max(0.0, 1.0 - visual_weight - character_weight)
    usage: dict[tuple[str, int], int] = {}
    used_scenes: list[dict[str, Any]] = []
    used_groups: set[tuple[str, int]] = set()
    used_starts: dict[str, list[float]] = {}
    clips: list[dict[str, Any]] = []

    for index, segment in enumerate(segments):
        need = max(0.2, float(segment["end"]) - float(segment["start"]))
        section = section_at(sections, float(segment["start"])) or {}
        section_label = str(section.get("label") or "")
        lyric_text = _lyric_at(lyric_lines, float(segment["start"]), float(segment["end"]))
        blocked: set[tuple[str, int]] = set()
        best = None
        source_start = 0.0
        source_duration = need
        while True:
            candidates = pool
            if not allow_reuse:
                unused = [
                    candidate
                    for candidate in pool
                    if usage.get((candidate["video_id"], int(candidate["scene_id"])), 0) == 0
                    and (candidate["video_id"], int(candidate["scene_id"])) not in blocked
                    and not _group_used(candidate, used_groups)
                    and not _repeats_used_scene(candidate, used_scenes, config)
                ]
                if not unused:
                    raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
                long_enough = [candidate for candidate in unused if candidate["scene_duration"] + 0.05 >= need]
                candidates = long_enough or unused
            elif blocked:
                candidates = [
                    candidate
                    for candidate in pool
                    if (candidate["video_id"], int(candidate["scene_id"])) not in blocked
                ]
                if not candidates:
                    raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
            best = None
            best_score = float("-inf")
            for candidate in candidates:
                key = (candidate["video_id"], int(candidate["scene_id"]))
                used = usage.get(key, 0)
                length_score = min(candidate["scene_duration"] / need, 1.5)
                score = (
                    length_score * remain
                    + candidate["visual_score"] * visual_weight
                    + candidate["character_score"] * character_weight
                    - used * reuse_penalty
                )
                score += _spread_bonus(candidate, used_starts, config)
                score += _section_scene_bonus(section_label, candidate)
                score += _lyric_scene_bonus(lyric_text, candidate)
                score += _vector_bonus(candidate, clips, section_label, config)
                if clips and candidate["video_id"] == clips[-1]["video_id"] and len({item["video_id"] for item in pool}) > 1:
                    score -= 0.08
                if score > best_score:
                    best_score = score
                    best = candidate
            assert best is not None
            video_duration = max(best["video_duration"], best["scene_end"])
            source_start = best["scene_start"]
            if best["scene_duration"] > need:
                offset = (best["scene_duration"] - need) / 2
                source_start = best["scene_start"] + offset
            if source_start + need > video_duration:
                source_start = max(0.0, video_duration - need)
            source_duration = min(need, max(0.2, video_duration - source_start))
            threshold = float(config.get("editing", {}).get("text_threshold", 0.72))
            if _window_has_text(best, source_start, source_duration, threshold):
                blocked.add((best["video_id"], int(best["scene_id"])))
                continue
            break
        key = (best["video_id"], int(best["scene_id"]))
        usage[key] = usage.get(key, 0) + 1
        used_scenes.append(best)
        group_key = _group_key(best)
        if group_key is not None:
            used_groups.add(group_key)
        used_starts.setdefault(str(best["video_id"]), []).append(float(best["scene_start"]))
        previous_section = str(clips[-1].get("section") or "") if clips else ""
        clips.append(
            {
                "index": index,
                "timeline_start": segment["start"],
                "timeline_end": segment["end"],
                "video_id": best["video_id"],
                "video_path": best["video_path"],
                "scene_id": best["scene_id"],
                "source_start": round(source_start, 3),
                "source_duration": round(source_duration, 3),
                "window_start": round(float(best.get("window_start") or 0.0), 3),
                "window_end": round(float(best.get("window_end") or best["scene_end"]), 3),
                "section": section_label,
                "caption": best.get("caption") or "",
                "lyric": lyric_text,
                "vector": best.get("vector"),
                "transition": _choose_transition(
                    index=index,
                    total=len(segments),
                    section=section_label,
                    previous_section=previous_section,
                    duration=source_duration,
                ),
            }
        )

    return {
        "audio_duration": float(rhythm["duration"]),
        "bpm": rhythm.get("bpm"),
        "clip_count": len(clips),
        "clips": clips,
    }


def _spread_bonus(
    candidate: dict[str, Any],
    used_starts: dict[str, list[float]],
    config: dict[str, Any],
) -> float:
    starts = used_starts.get(str(candidate.get("video_id") or "")) or []
    if not starts:
        return 0.0
    editing = config.get("editing") or {}
    weight = float(editing.get("spread_weight", 0.10))
    span = float(editing.get("spread_span_sec", 45.0))
    if weight <= 0 or span <= 0:
        return 0.0
    nearest = min(abs(float(candidate["scene_start"]) - item) for item in starts)
    return weight * min(nearest / span, 1.0)


def _window_has_text(
    candidate: dict[str, Any],
    source_start: float,
    source_duration: float,
    threshold: float,
) -> bool:
    path = Path(str(candidate.get("video_path") or ""))
    if not path.is_file():
        return False
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return False
    hits = 0
    checked = 0
    try:
        for ratio in (0.15, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
            stamp = source_start + max(source_duration, 0.0) * ratio
            capture.set(cv2.CAP_PROP_POS_MSEC, max(stamp, 0.0) * 1000)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            checked += 1
            if frame_has_text(frame, threshold=threshold):
                hits += 1
                if hits >= 1:
                    return True
    finally:
        capture.release()
    return checked > 0 and hits >= 1


def _group_key(candidate: dict[str, Any]) -> tuple[str, int] | None:
    if candidate.get("scene_group") is None:
        return None
    return (str(candidate.get("video_id") or ""), int(candidate["scene_group"]))


def _group_used(candidate: dict[str, Any], used_groups: set[tuple[str, int]]) -> bool:
    key = _group_key(candidate)
    return key is not None and key in used_groups


def _repeats_used_scene(
    candidate: dict[str, Any],
    used_scenes: list[dict[str, Any]],
    config: dict[str, Any],
) -> bool:
    for used in used_scenes:
        if scenes_are_duplicate(
            candidate,
            used,
            str(candidate.get("video_id") or ""),
            str(used.get("video_id") or ""),
            config,
        ):
            return True
    return False


def _cut_stride(
    beats_per_cut: int,
    timestamp: float,
    energy_curve: list[dict[str, Any]],
    mean_energy: Optional[float],
    sections: Optional[list[dict[str, Any]]] = None,
) -> int:
    stride = beats_per_cut
    if energy_curve and mean_energy is not None and mean_energy > 0:
        local = _curve_value(energy_curve, timestamp)
        if local >= mean_energy * 1.2:
            stride = max(1, beats_per_cut // 2)
        elif local <= mean_energy * 0.75:
            stride = beats_per_cut + 2
    section = section_at(sections or [], timestamp) or {}
    label = str(section.get("label") or "")
    if label == "chorus":
        stride = max(1, min(stride, max(1, beats_per_cut // 2)))
    elif label in {"intro", "outro", "inst"}:
        stride = max(stride, beats_per_cut + 1)
    return stride


def _lyric_at(lyrics: list[dict[str, Any]], start: float, end: float) -> str:
    texts = []
    for line in lyrics:
        line_start = float(line.get("start") or 0.0)
        line_end = float(line.get("end") or line_start)
        if line_end > start and line_start < end:
            text = str(line.get("text") or "").strip()
            if text:
                texts.append(text)
    return " ".join(texts)


def _lyric_scene_bonus(lyric_text: str, candidate: dict[str, Any]) -> float:
    if not lyric_text:
        return 0.0
    shot_scale = str(candidate.get("shot_scale") or "")
    mood = str(candidate.get("mood") or "")
    motion = float(candidate.get("motion") or 0.0)
    bonus = 0.0
    if _contains_any(lyric_text, ("眼", "淚", "臉", "看", "你", "我", "心")) and shot_scale == "close":
        bonus += 0.14
    if _contains_any(lyric_text, ("天", "海", "風", "世界", "星", "遠", "街")) and shot_scale == "wide":
        bonus += 0.14
    if _contains_any(lyric_text, ("夜", "暗", "傷", "別", "雨", "淚")) and mood == "dark":
        bonus += 0.1
    if _contains_any(lyric_text, ("光", "花", "夏", "笑", "晴")) and mood == "vivid":
        bonus += 0.1
    if _contains_any(lyric_text, ("跑", "飛", "戰", "跳", "追", "衝")) and motion >= 0.06:
        bonus += 0.12
    return bonus


def _contains_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _snap_to_onset(beat: float, onset_times: list[float], window: float = 0.08) -> float:
    if not onset_times:
        return beat
    nearest = min(onset_times, key=lambda item: abs(item - beat))
    if abs(nearest - beat) <= window:
        return nearest
    return beat


def _vector_bonus(
    candidate: dict[str, Any],
    clips: list[dict[str, Any]],
    section_label: str,
    config: dict[str, Any],
) -> float:
    if not clips:
        return 0.0
    previous = clips[-1]
    similarity = cosine_similarity(candidate.get("vector"), previous.get("vector"))
    if similarity is None:
        return 0.0
    editing = config.get("editing") or {}
    previous_section = str(previous.get("section") or "")
    if previous_section and section_label and previous_section == section_label:
        return float(editing.get("vector_continuity", 0.16)) * max(similarity, 0.0)
    if previous_section and section_label and previous_section != section_label:
        return float(editing.get("vector_contrast", 0.18)) * max(1.0 - similarity, 0.0)
    return 0.0


def _choose_transition(
    index: int,
    total: int,
    section: str,
    previous_section: str,
    duration: float,
) -> str:
    if duration < 0.45:
        return "cut"
    if index == 0 or index == total - 1:
        return "fade"
    if previous_section and section and previous_section != section:
        return "flash" if section == "chorus" else "dissolve"
    return "cut"


def _section_scene_bonus(label: str, candidate: dict[str, Any]) -> float:
    motion = float(candidate.get("motion") or 0.0)
    shot_scale = str(candidate.get("shot_scale") or "")
    mood = str(candidate.get("mood") or "")
    if label == "chorus":
        return (0.18 if motion >= 0.06 else 0.0) + (0.08 if shot_scale == "close" else 0.0)
    if label in {"intro", "outro"}:
        return (0.12 if motion < 0.05 else 0.0) + (0.08 if shot_scale == "wide" else 0.0)
    if label == "verse":
        return 0.08 if shot_scale in {"close", "medium"} else 0.0
    if label == "bridge":
        return 0.08 if mood in {"dark", "calm"} else 0.0
    return 0.0


def _mean_curve(curve: list[dict[str, Any]]) -> Optional[float]:
    values = [float(item.get("value") or 0.0) for item in curve]
    if not values:
        return None
    return sum(values) / len(values)


def _curve_value(curve: list[dict[str, Any]], timestamp: float) -> float:
    nearest = min(curve, key=lambda item: abs(float(item.get("time") or 0.0) - timestamp))
    return float(nearest.get("value") or 0.0)
