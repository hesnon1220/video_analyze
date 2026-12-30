from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.pipeline import embeddings
from auto_amv.pipeline.similarity import scenes_are_duplicate
from auto_amv.pipeline.structure import section_at
from auto_amv.pipeline.textcheck import frame_has_text
from auto_amv.pipeline.vectors import cosine_similarity

logger = logging.getLogger(__name__)
RECHECK_WIDTH = 1280


def build_beat_segments(rhythm: dict[str, Any], config: dict[str, Any]) -> list[dict[str, float]]:
    duration = float(rhythm.get("duration") or 0.0)
    if duration <= 0:
        raise ValueError("audio duration must be positive")

    editing = config.get("editing", {})
    rhythm_cfg = config.get("rhythm", {})
    min_clip = float(editing.get("min_clip_length", 0.8))
    max_clip = float(editing.get("max_clip_length", 8.0))
    hold_min = float(editing.get("hold_min_sec", 3.0))
    hold_target = float(editing.get("hold_target_sec", 4.0))
    hold_max = float(editing.get("hold_max_sec", 5.0))
    insert_beats = max(1, int(editing.get("insert_beats", 2)))
    insert_group = max(1, int(editing.get("insert_group", 3)))
    insert_mode = str(editing.get("insert_mode") or "chorus")
    manual_beats = int(rhythm_cfg.get("beats_per_cut") or 0)
    beat_times = [float(item) for item in rhythm.get("beat_times") or [] if 0 <= float(item) <= duration]
    onset_times = [float(item) for item in rhythm.get("onset_times") or [] if 0 <= float(item) <= duration]
    energy_curve = rhythm.get("energy_curve") or []
    mean_energy = _mean_curve(energy_curve)
    sections = rhythm.get("sections") or []
    interval = _beat_interval(rhythm, beat_times)
    beat_times = _complete_beat_grid(rhythm, beat_times, duration, interval)

    if duration + 1e-6 < hold_min:
        return [{"start": 0.0, "end": round(duration, 3)}]

    configured_holds = int(editing.get("hold_beats") or 0)
    if manual_beats > 0:
        hold_beats = manual_beats
    elif configured_holds > 0:
        hold_beats = configured_holds
    else:
        hold_beats = _beats_for_span(hold_target, interval, hold_min, min(hold_max, max_clip))
    cuts = [0.0]
    if beat_times:
        index = 0
        inserts_left = 0
        hold_after_group = False
        while index < len(beat_times):
            beat = beat_times[index]
            label = str((section_at(sections, beat) or {}).get("label") or "")
            if (
                inserts_left <= 0
                and not hold_after_group
                and _allow_insert(insert_mode, label, beat, energy_curve, mean_energy)
            ):
                inserts_left = insert_group
            inserting = inserts_left > 0
            stride = insert_beats if inserting else hold_beats
            if inserting:
                inserts_left -= 1
                hold_after_group = inserts_left <= 0
            else:
                hold_after_group = False
            next_index = index + stride
            if next_index >= len(beat_times):
                break
            snapped = _snap_to_onset(beat_times[next_index], onset_times)
            span = snapped - cuts[-1]
            floor = min_clip if inserting else min(hold_min, hold_max, max_clip)
            if span + 1e-6 >= floor and (inserting or duration - snapped >= min(hold_min, 1.6)):
                cuts.append(round(snapped, 3))
            index = next_index
    else:
        cursor = min(hold_target, max_clip)
        while cursor < duration - min(hold_min, duration - cursor):
            cuts.append(round(cursor, 3))
            cursor += min(hold_target, max_clip)

    if duration - cuts[-1] < min(hold_min, 1.2) and len(cuts) > 1:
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
    semantic = _semantic_index(config, videos)
    bands: Optional[tuple] = None
    pool: list[dict[str, Any]] = []
    for video in videos:
        video_duration = float((video.get("info") or {}).get("duration") or 0.0)
        scenes = video.get("scenes") or []
        if not video_duration and scenes:
            video_duration = float(scenes[-1]["end_time"])
        window = video.get("content_window") or {}
        window_start = float(window.get("start") or 0.0)
        window_end = float(window.get("end") or video_duration or 0.0)
        split_scenes: list[dict[str, Any]] = []
        for original_scene in scenes:
            parts = original_scene.get("material_parts") or []
            if parts:
                for part in parts:
                    start = max(float(original_scene["start_time"]), float(part["start_time"]))
                    end = min(float(original_scene["end_time"]), float(part["end_time"]))
                    if end > start:
                        split_scenes.append(
                            {**original_scene, "start_time": start, "end_time": end, "duration": end - start}
                        )
            else:
                split_scenes.append(original_scene)
        for scene in split_scenes:
            if (
                scene.get("interstitial")
                or scene.get("static")
                or scene.get("material_status") == "excluded"
            ):
                continue
            extra: dict[str, Any] = {}
            if semantic is not None:
                row = semantic.row(video["id"], scene["id"])
                if row is not None:
                    extra["semantic_row"] = row
            penalty = _small_text_penalty(scene, config)
            if penalty:
                extra["text_penalty"] = penalty
            samples = _stored_text(scene)
            if samples:
                if bands is None:
                    bands = _subtitle_bands(config)
                extra["text_samples"] = samples
                extra["text_bands"] = bands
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
                    **({"text_fallback": True} if scene.get("has_text") else {}),
                    **({"preferred": True} if scene.get("material_status") == "preferred" else {}),
                    "window_start": max(window_start, float(scene["start_time"])),
                    "window_end": min(
                        window_end if window_end > 0 else float(scene["end_time"]),
                        float(scene["end_time"]),
                    ),
                    "id": scene["id"],
                    **extra,
                }
            )
    if not pool:
        raise ValueError("no scenes available for editing")

    allow_reuse = bool(config.get("editing", {}).get("allow_reuse", False))
    reuse_penalty = float(config.get("editing", {}).get("reuse_penalty", 0.35))
    visual_weight = float(config.get("editing", {}).get("visual_weight", 0.45))
    character_weight = float(config.get("editing", {}).get("character_weight", 0.0))
    remain = max(0.0, 1.0 - visual_weight - character_weight)
    min_clip = float(config.get("editing", {}).get("min_clip_length", 0.8))
    max_clip = float(config.get("editing", {}).get("max_clip_length", 8.0))
    anchors = sorted(
        {
            round(float(item), 3)
            for item in list(rhythm.get("beat_times") or []) + list(rhythm.get("onset_times") or [])
            if 0 <= float(item) <= float(rhythm["duration"])
        }
    )
    usage: dict[tuple[str, int], int] = {}
    used_scenes: list[dict[str, Any]] = []
    used_groups: set[tuple[str, int]] = set()
    used_starts: dict[str, list[float]] = {}
    clips: list[dict[str, Any]] = []
    frame_cache: dict[tuple, Optional[bool]] = {}
    keyword_scale = _keyword_lyric_scale(config)
    duplicate_penalty = _duplicate_penalty(config) if semantic is not None else 0.0
    duplicates = _NearDuplicates(semantic) if semantic is not None and duplicate_penalty else None
    previous_row: Optional[int] = None

    index = 0
    while index < len(segments):
        segment = segments[index]
        need = max(0.2, float(segment["end"]) - float(segment["start"]))
        section = section_at(sections, float(segment["start"])) or {}
        section_label = str(section.get("label") or "")
        lyric_text = _lyric_at(lyric_lines, float(segment["start"]), float(segment["end"]))
        blocked: set[tuple[str, int]] = set()
        # Scenes whose stored text samples leave no clean window for this segment.
        text_blocked: set[tuple[str, int]] = set()
        text_relaxed: set[tuple[str, int]] = set()
        same_section = _same_section(clips[-1].get("section"), section_label) if clips else None
        best = None
        source_start = 0.0
        source_duration = need
        while True:
            candidates = pool
            span_scores = None
            if semantic is not None and semantic.lyric_weight:
                current = segments[index]
                span_scores = semantic.span_scores(lyric_lines, float(current["start"]), float(current["end"]))
            if not allow_reuse:
                unused = [
                    candidate
                    for candidate in pool
                    if usage.get((candidate["video_id"], int(candidate["scene_id"])), 0) == 0
                    and (candidate["video_id"], int(candidate["scene_id"])) not in blocked
                    and not _group_used(candidate, used_groups)
                    and not _repeats_used_scene(candidate, used_scenes, config)
                ]
                if not unused and text_blocked:
                    text_relaxed |= text_blocked
                    blocked -= text_blocked
                    text_blocked.clear()
                    continue
                if not unused:
                    raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
                unused = _prefer_clean_scenes(unused)
                long_enough = [candidate for candidate in unused if candidate["scene_duration"] + 0.02 >= need]
                if long_enough:
                    candidates = long_enough
                elif index < len(segments) - 1:
                    candidates = [candidate for candidate in unused if candidate["scene_duration"] + 0.02 >= min_clip]
                    if not candidates and text_blocked:
                        text_relaxed |= text_blocked
                        blocked -= text_blocked
                        text_blocked.clear()
                        continue
                    if not candidates:
                        raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
                else:
                    longest = max((float(item["scene_duration"]) for item in unused), default=0.0)
                    if _split_tail_to_fit(segments, index, longest, anchors, min_clip, float(rhythm["duration"])):
                        need = max(0.2, float(segments[index]["end"]) - float(segments[index]["start"]))
                        segment = segments[index]
                        blocked.clear()
                        text_blocked.clear()
                        text_relaxed.clear()
                        continue
                    if text_blocked:
                        text_relaxed |= text_blocked
                        blocked -= text_blocked
                        text_blocked.clear()
                        continue
                    raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
            elif blocked:
                candidates = [
                    candidate
                    for candidate in pool
                    if (candidate["video_id"], int(candidate["scene_id"])) not in blocked
                    and (
                        candidate["scene_duration"] + 0.02 >= need
                        or (index < len(segments) - 1 and candidate["scene_duration"] + 0.02 >= min_clip)
                    )
                ]
                candidates = _prefer_clean_scenes(candidates)
                if not candidates and text_blocked:
                    text_relaxed |= text_blocked
                    blocked -= text_blocked
                    text_blocked.clear()
                    continue
                if not candidates:
                    raise ValueError("可用的不重複鏡頭不足，請增加影片或縮短音樂")
            else:
                candidates = _prefer_clean_scenes(candidates)
            best = None
            best_score = float("-inf")
            for candidate in candidates:
                key = (candidate["video_id"], int(candidate["scene_id"]))
                used = usage.get(key, 0)
                length_score = _length_fit(float(candidate["scene_duration"]), need)
                score = (
                    length_score * remain
                    + candidate["visual_score"] * visual_weight
                    + candidate["character_score"] * character_weight
                    - used * reuse_penalty
                )
                if candidate.get("preferred"):
                    score += 2.0
                score += _spread_bonus(candidate, used_starts, config)
                score += _section_scene_bonus(section_label, candidate)
                row = candidate.get("semantic_row")
                if span_scores is not None and row is not None:
                    score += _lyric_scene_bonus(lyric_text, candidate) * keyword_scale
                    score += semantic.lyric_bonus(span_scores, row)
                else:
                    score += _lyric_scene_bonus(lyric_text, candidate)
                score += _vector_bonus(candidate, clips, section_label, config)
                if row is not None:
                    score += semantic.flow_bonus(previous_row, row, same_section)
                    if duplicates is not None and duplicates.hit(row):
                        score -= duplicate_penalty
                if "text_penalty" in candidate:
                    score -= candidate["text_penalty"]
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
            elif best["scene_duration"] + 0.05 < need:
                source_start = best["scene_start"]
            scene_start = float(best["scene_start"])
            scene_end = float(best["scene_end"])
            window_end = min(float(best.get("window_end") or video_duration or scene_end), scene_end)
            if source_start < scene_start:
                source_start = scene_start
            if source_start + need > window_end:
                source_start = max(scene_start, window_end - need)
            if source_start + need > scene_end + 0.0005 or source_start + need > video_duration + 0.0005:
                fitted = _fit_segment_to_scene(
                    segments,
                    index,
                    float(best["scene_duration"]),
                    anchors,
                    min_clip,
                    max_clip,
                    float(rhythm["duration"]),
                )
                if fitted:
                    need = max(0.2, float(segments[index]["end"]) - float(segments[index]["start"]))
                    blocked.clear()
                    text_blocked.clear()
                    text_relaxed.clear()
                    continue
                blocked.add((best["video_id"], int(best["scene_id"])))
                continue
            source_duration = need
            threshold = float(config.get("editing", {}).get("text_threshold", 0.72))
            best_key = (best["video_id"], int(best["scene_id"]))
            if best.get("text_fallback"):
                safe_start = source_start
                if best.get("text_samples"):
                    # A last-resort scene may still have a stretch without text.
                    clear = _text_free_start(best, source_start, source_duration, threshold)
                    if clear is not None:
                        safe_start = clear
            elif best_key in text_relaxed:
                safe_start = source_start
            elif best.get("text_samples"):
                safe_start = _text_free_start(best, source_start, source_duration, threshold)
                if safe_start is None:
                    text_blocked.add(best_key)
            else:
                safe_start = _text_free_start(best, source_start, source_duration, threshold, cache=frame_cache)
            if safe_start is None:
                blocked.add(best_key)
                continue
            source_start = safe_start
            break
        key = (best["video_id"], int(best["scene_id"]))
        usage[key] = usage.get(key, 0) + 1
        used_scenes.append(best)
        group_key = _group_key(best)
        if group_key is not None:
            used_groups.add(group_key)
        _consume_overlapping_scenes(
            best,
            source_start,
            source_duration,
            pool,
            usage,
            used_scenes,
            used_groups,
        )
        used_starts.setdefault(str(best["video_id"]), []).append(float(best["scene_start"]))
        previous_row = best.get("semantic_row")
        if duplicates is not None:
            duplicates.add(previous_row)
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
        index += 1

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


def _setting(config: Optional[dict[str, Any]], key: str, default: float) -> float:
    value = ((config or {}).get("editing") or {}).get(key)
    try:
        number = float(default if value is None else value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _semantic_index(
    config: Optional[dict[str, Any]],
    videos: list[dict[str, Any]],
    work_dir: Optional[Path] = None,
) -> Optional[embeddings.SemanticIndex]:
    """Stored semantic vectors for planning. Unreadable vectors fall back to the basic scoring."""
    try:
        if work_dir is not None:
            return embeddings.build_index(work_dir, videos, config)
        return embeddings.index_for(config, videos)
    except Exception as exc:
        logger.warning("semantic vectors unavailable (%s)", type(exc).__name__)
        return None


def _keyword_lyric_scale(config: Optional[dict[str, Any]]) -> float:
    return max(0.0, _setting(config, "keyword_lyric_scale", 0.7))


def _duplicate_penalty(config: Optional[dict[str, Any]]) -> float:
    return max(0.0, _setting(config, "semantic_duplicate_penalty", 0.25))


def _small_text_penalty(scene: dict[str, Any], config: Optional[dict[str, Any]]) -> float:
    if scene.get("text_method") != "ppocr" or scene.get("has_text"):
        return 0.0
    try:
        score = float(scene.get("text_score") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, _setting(config, "small_text_penalty", 0.04)) if score > 0 else 0.0


def _same_section(previous: Any, current: Any) -> Optional[bool]:
    previous, current = str(previous or ""), str(current or "")
    if not previous or not current:
        return None
    return previous == current


class _NearDuplicates:
    """Rows that nearly repeat an already chosen scene. Used only to lower scores."""

    def __init__(self, index: embeddings.SemanticIndex):
        self.index = index
        self.neighbors: dict[int, list[int]] = {}
        self.hits: set[int] = set()

    def near(self, row: int) -> list[int]:
        if row not in self.neighbors:
            scores = self.index.vectors @ self.index.vectors[row]
            limit = self.index.duplicate
            found = []
            for other in np.flatnonzero(scores >= limit - 1e-4).tolist():
                # Settle borderline pairs with the same comparison the index uses.
                if other != row and (scores[other] > limit + 1e-4 or self.index.near_duplicate(row, other)):
                    found.append(other)
            self.neighbors[row] = found
        return self.neighbors[row]

    def add(self, row: Optional[int]) -> None:
        if row is not None:
            self.hits.update(self.near(row))

    def hit(self, row: Optional[int]) -> bool:
        return row is not None and row in self.hits


def _stored_text(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """Usable stored text samples in time order, or [] when the scene has none."""
    samples = scene.get("text_samples")
    if not isinstance(samples, list) or not samples:
        return []
    try:
        for sample in samples:
            if not isinstance(sample, dict) or not math.isfinite(float(sample["t"])):
                return []
            for box in sample.get("boxes") or []:
                if len(box) < 6 or not all(isinstance(v, (int, float)) for v in box[:6]):
                    return []
    except (KeyError, TypeError, ValueError):
        return []
    return sorted(samples, key=lambda sample: float(sample["t"]))


def _subtitle_bands(config: Optional[dict[str, Any]]) -> tuple:
    from auto_amv.pipeline.text_detect import subtitle_bands

    return subtitle_bands(config)


def _stored_window_has_text(
    samples: list[dict[str, Any]], start: float, duration: float, bands: Optional[tuple] = None
) -> bool:
    from auto_amv.pipeline.text_detect import DEFAULT_BAND, window_has_text

    return window_has_text(samples, start, duration, bands or (DEFAULT_BAND,))


def _text_spans(samples: list[dict[str, Any]], bands: Optional[tuple] = None) -> list[tuple[float, float]]:
    """Spans to avoid, split halfway between samples like text_detect.window_has_text."""
    from auto_amv.pipeline.text_detect import DEFAULT_BAND, SCORE_AVOID, judge

    bands = bands or (DEFAULT_BAND,)
    times = [float(sample["t"]) for sample in samples]
    spans: list[tuple[float, float]] = []
    for i, sample in enumerate(samples):
        if not sample.get("boxes") or judge(sample, bands) < SCORE_AVOID:
            continue
        left = (times[i - 1] + times[i]) / 2 if i else -math.inf
        right = (times[i] + times[i + 1]) / 2 if i + 1 < len(times) else math.inf
        if spans and spans[-1][1] >= left:
            spans[-1] = (spans[-1][0], right)
        else:
            spans.append((left, right))
    return spans


def _clear_start(
    samples: list[dict[str, Any]],
    start: float,
    end: float,
    preferred: float,
    duration: float,
    bands: Optional[tuple] = None,
    spans: Optional[list[tuple[float, float]]] = None,
) -> Optional[float]:
    """Start inside [start, end] closest to `preferred` that avoids stored text, or None."""
    if spans is None:
        spans = _text_spans(samples, bands)
    if not spans:
        return preferred
    if not _stored_window_has_text(samples, preferred, duration, bands):
        return preferred
    earliest = math.ceil(start * 1000 - 1e-6) / 1000
    latest = math.floor((end - duration) * 1000 + 1e-6) / 1000
    if latest < earliest:
        return None
    options = {earliest, latest}
    for left, right in spans:
        # Round away from the blocked span so the clip does not touch it.
        if math.isfinite(right):
            options.add(math.ceil(right * 1000 + 1e-3) / 1000)
        if math.isfinite(left):
            options.add(math.floor((left - duration) * 1000 - 1e-3) / 1000)
    for option in sorted(options, key=lambda item: (abs(item - preferred), item)):
        if earliest <= option <= latest and not _stored_window_has_text(samples, option, duration, bands):
            return round(option, 3)
    return None


def _text_free_start(
    candidate: dict[str, Any],
    preferred_start: float,
    source_duration: float,
    threshold: float,
    cache: Optional[dict[tuple, Optional[bool]]] = None,
) -> Optional[float]:
    scene_start = float(candidate["scene_start"])
    scene_end = float(candidate["scene_end"])
    samples = _stored_text(candidate)
    if samples:
        low = max(scene_start, float(candidate.get("window_start") or scene_start))
        high = min(scene_end, float(candidate.get("window_end") or scene_end))
        found = _clear_start(samples, low, high, round(preferred_start, 3), source_duration,
                             candidate.get("text_bands"))
        return None if found is None else round(found, 3)
    latest = max(scene_start, scene_end - source_duration)
    options = [preferred_start, scene_start, latest, (scene_start + latest) / 2]
    seen: set[float] = set()
    extra = {} if cache is None else {"cache": cache}
    for start in options:
        stamp = round(min(max(start, scene_start), latest), 3)
        if stamp in seen:
            continue
        seen.add(stamp)
        if stamp + source_duration > scene_end + 0.02:
            continue
        if not _window_has_text(candidate, stamp, source_duration, threshold, **extra):
            return stamp
    if not Path(str(candidate.get("video_path") or "")).is_file():
        return round(preferred_start, 3)
    return None


def _recheck_frame(frame: Any) -> Any:
    width = int(frame.shape[1])
    if width <= RECHECK_WIDTH:
        return frame
    height = max(1, int(round(frame.shape[0] * RECHECK_WIDTH / width)))
    return cv2.resize(frame, (RECHECK_WIDTH, height), interpolation=cv2.INTER_AREA)


def _window_has_text(
    candidate: dict[str, Any],
    source_start: float,
    source_duration: float,
    threshold: float,
    cache: Optional[dict[tuple, Optional[bool]]] = None,
) -> bool:
    samples = _stored_text(candidate)
    if samples:
        return _stored_window_has_text(samples, source_start, source_duration, candidate.get("text_bands"))
    path = Path(str(candidate.get("video_path") or ""))
    if not path.is_file():
        return False
    capture = None
    hits = 0
    checked = 0
    try:
        for ratio in (0.15, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
            stamp = max(source_start + max(source_duration, 0.0) * ratio, 0.0)
            key = (str(path), round(stamp, 4), threshold)
            if cache is not None and key in cache:
                found = cache[key]
            else:
                if capture is None:
                    capture = cv2.VideoCapture(str(path))
                    if not capture.isOpened():
                        return False
                capture.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000)
                ok, frame = capture.read()
                found = None
                if ok and frame is not None:
                    found = bool(frame_has_text(_recheck_frame(frame), threshold=threshold))
                if cache is not None:
                    cache[key] = found
            if found is None:
                continue
            checked += 1
            if found:
                hits += 1
                if hits >= 1:
                    return True
    finally:
        if capture is not None:
            capture.release()
    return checked > 0 and hits >= 1


def _consume_overlapping_scenes(
    chosen: dict[str, Any],
    source_start: float,
    source_duration: float,
    pool: list[dict[str, Any]],
    usage: dict[tuple[str, int], int],
    used_scenes: list[dict[str, Any]],
    used_groups: set[tuple[str, int]],
) -> None:
    used_end = source_start + source_duration
    for candidate in pool:
        if candidate["video_id"] != chosen["video_id"]:
            continue
        if candidate["scene_end"] <= source_start + 0.05 or candidate["scene_start"] >= used_end - 0.05:
            continue
        key = (str(candidate["video_id"]), int(candidate["scene_id"]))
        usage[key] = max(usage.get(key, 0), 1)
        if candidate not in used_scenes:
            used_scenes.append(candidate)
        group_key = _group_key(candidate)
        if group_key is not None:
            used_groups.add(group_key)


def _prefer_clean_scenes(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean = [candidate for candidate in candidates if not candidate.get("text_fallback")]
    return clean or candidates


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


def _complete_beat_grid(
    rhythm: dict[str, Any],
    beat_times: list[float],
    duration: float,
    interval: float,
) -> list[float]:
    if interval <= 0.05 or duration <= 0:
        return beat_times
    detected = sorted(item for item in beat_times if 0.0 < item < duration)
    if not detected:
        grid: list[float] = []
        cursor = interval
        while cursor < duration - 0.05:
            grid.append(round(cursor, 3))
            cursor += interval
        return grid

    grid: list[float] = []
    cursor = detected[0]
    while cursor - interval > 0.05:
        cursor -= interval
        grid.append(cursor)
    grid.reverse()
    grid.append(detected[0])
    for stamp in detected[1:]:
        previous = grid[-1]
        gap = stamp - previous
        if gap > interval * 1.6:
            steps = max(1, int(round(gap / interval)))
            for index in range(1, steps):
                grid.append(previous + gap * index / steps)
        if stamp - grid[-1] > 0.04:
            grid.append(stamp)
    cursor = grid[-1] + interval
    while cursor < duration - 0.05:
        grid.append(cursor)
        cursor += interval
    return [round(item, 3) for item in grid]


def _beat_interval(rhythm: dict[str, Any], beat_times: list[float]) -> float:
    gaps = [beat_times[index] - beat_times[index - 1] for index in range(1, len(beat_times))]
    gaps = [gap for gap in gaps if gap > 0.05]
    if gaps:
        gaps.sort()
        return gaps[len(gaps) // 2]
    bpm = float(rhythm.get("bpm") or 0.0)
    if bpm > 1:
        return 60.0 / bpm
    return 0.5


def _beats_for_span(target: float, interval: float, minimum: float, maximum: float) -> int:
    interval = max(interval, 0.05)
    beats = max(1, int(round(target / interval)))
    while beats > 1 and beats * interval > maximum + 1e-6:
        beats -= 1
    while (beats + 1) * interval <= maximum + 1e-6 and beats * interval + 1e-6 < minimum:
        beats += 1
    return max(1, beats)


def _allow_insert(
    mode: str,
    label: str,
    timestamp: float,
    energy_curve: list[dict[str, Any]],
    mean_energy: Optional[float],
) -> bool:
    if label in {"intro", "outro", "inst"}:
        return False
    local = _curve_value(energy_curve, timestamp) if energy_curve else None
    loud = bool(mean_energy and local is not None and local >= mean_energy * 1.2)
    if mode == "rare":
        return label == "chorus" and loud
    if mode == "energy":
        return label == "chorus" or loud
    return label == "chorus"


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


def _length_fit(scene_duration: float, need: float) -> float:
    if need <= 0:
        return 0.0
    if scene_duration + 0.02 < need:
        return max(0.0, scene_duration / need) * 0.4
    leftover = max(0.0, scene_duration - need)
    return max(0.35, 1.0 - leftover / max(scene_duration, need))


def _split_tail_to_fit(
    segments: list[dict[str, float]],
    index: int,
    longest_scene: float,
    anchors: list[float],
    min_clip: float,
    duration: float,
) -> bool:
    if index != len(segments) - 1 or longest_scene + 0.02 < min_clip:
        return False
    start = float(segments[index]["start"])
    end = float(segments[index]["end"])
    if end - start <= longest_scene + 0.02:
        return False
    limit = start + longest_scene
    candidates = [
        item
        for item in anchors
        if start + min_clip - 1e-6 <= item <= limit + 1e-6 and item <= end - min_clip + 1e-6
    ]
    if candidates:
        cut = max(candidates)
    else:
        cut = min(limit, end - min_clip)
        if cut < start + min_clip:
            return False
    segments[index]["end"] = round(cut, 3)
    segments.append({"start": round(cut, 3), "end": round(duration, 3)})
    return True


def _fit_segment_to_scene(
    segments: list[dict[str, float]],
    index: int,
    scene_duration: float,
    anchors: list[float],
    min_clip: float,
    max_clip: float,
    duration: float,
) -> bool:
    if index >= len(segments) - 1:
        return False
    start = float(segments[index]["start"])
    end = float(segments[index]["end"])
    limit = min(end, start + max(scene_duration, 0.0))
    candidates = [
        item
        for item in anchors
        if start + min_clip - 1e-6 <= item <= limit + 1e-6 and item < end - 0.05
    ]
    if not candidates:
        return False
    fitted = max(candidates)
    if fitted <= start + 0.05:
        return False
    segments[index]["end"] = round(fitted, 3)
    segments[index + 1]["start"] = round(fitted, 3)
    _split_long_segment(segments, index + 1, anchors, max_clip, min_clip, duration)
    return True


def _split_long_segment(
    segments: list[dict[str, float]],
    index: int,
    anchors: list[float],
    max_clip: float,
    min_clip: float,
    duration: float,
) -> None:
    if index >= len(segments):
        return
    segment = segments[index]
    while float(segment["end"]) - float(segment["start"]) > max_clip + 0.05:
        limit = float(segment["start"]) + max_clip
        candidates = [
            item
            for item in anchors
            if float(segment["start"]) + min_clip - 1e-6 <= item <= limit + 1e-6
            and item <= float(segment["end"]) - min_clip + 1e-6
        ]
        if not candidates:
            break
        cut = max(candidates)
        segments.insert(index + 1, {"start": round(cut, 3), "end": float(segment["end"])})
        segment["end"] = round(cut, 3)
        segment = segments[index]
    if index == len(segments) - 1:
        segments[index]["end"] = round(duration, 3)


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
    if index == 0 or index == total - 1:
        return "fade" if duration >= 2.0 else "cut"
    if previous_section and section and previous_section != section:
        if section == "chorus":
            return "flash"
        return "dissolve" if duration >= 2.0 else "cut"
    if duration < 2.0:
        return "cut"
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
