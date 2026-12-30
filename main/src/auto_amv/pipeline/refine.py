from __future__ import annotations

import copy
from typing import Any, Optional

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.edit_schema import EditSchemaError, validate_edit
from auto_amv.pipeline.fit_score import (
    blend_similarity,
    load_semantic_index,
    load_spectrum,
    public_fit_score,
    score_edit,
    semantic_blend,
)
from auto_amv.pipeline.planner import (
    _clear_start,
    _duplicate_penalty,
    _NearDuplicates,
    _small_text_penalty,
    _stored_text,
    _stored_window_has_text,
    _subtitle_bands,
)
from auto_amv.pipeline.similarity import scenes_are_duplicate
from auto_amv.pipeline.vectors import cosine_similarity


def refine_edit(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
    audio_path: Optional[Any] = None,
    semantic_index: Optional[Any] = None,
) -> dict[str, Any]:
    settings = (config or {}).get("refine") or {}
    max_rounds = int(settings.get("max_rounds", 5))
    min_delta = float(settings.get("min_delta", 0.004))
    spectrum = load_spectrum(audio_path)
    extra = _index_arg(semantic_index, config, videos)
    current = validate_edit(plan, videos, float(rhythm.get("duration") or plan.get("audio_duration") or 0.0))
    best = copy.deepcopy(current)
    best_score = score_edit(best, videos, rhythm, audio_path=audio_path, config=config, spectrum=spectrum, **extra)
    history = [{"round": 0, "score": public_fit_score(best_score), "actions": []}]
    converged = False
    for round_index in range(1, max_rounds + 1):
        check_cancelled()
        candidate, actions = adjust_edit(
            best,
            videos,
            rhythm,
            best_score,
            config=config,
            **extra,
        )
        if not actions:
            converged = True
            break
        try:
            candidate = validate_edit(candidate, videos, float(rhythm.get("duration") or 0.0))
        except EditSchemaError:
            converged = True
            break
        candidate_score = score_edit(candidate, videos, rhythm, audio_path=audio_path, config=config, spectrum=spectrum, **extra)
        history.append({"round": round_index, "score": public_fit_score(candidate_score), "actions": actions})
        if float(candidate_score["total"]) >= float(best_score["total"]) + min_delta:
            best = candidate
            best_score = candidate_score
            continue
        if float(candidate_score["total"]) > float(best_score["total"]):
            best = candidate
            best_score = candidate_score
        converged = True
        break
    else:
        converged = True
    report = public_fit_score(best_score)
    report["rounds"] = len(history) - 1
    report["converged"] = converged
    locked = locked_from_config(config)
    if locked:
        best = restore_locked_clips(best, current, locked)
        try:
            best = validate_edit(best, videos, float(rhythm.get("duration") or best.get("audio_duration") or 0.0))
        except EditSchemaError:
            best = current
    report["history"] = [
        {
            "round": item["round"],
            "total": (item["score"] or {}).get("total"),
            "rhythm": (item["score"] or {}).get("rhythm"),
            "continuity": (item["score"] or {}).get("continuity"),
            "color": (item["score"] or {}).get("color"),
            "spectrum": (item["score"] or {}).get("spectrum"),
            "flash_count": (item["score"] or {}).get("flash_count"),
            "actions": item["actions"],
        }
        for item in history
    ]
    best["refine"] = {
        "total": report["total"],
        "rounds": report["rounds"],
        "converged": report["converged"],
    }
    return {"plan": best, "score": report}


def adjust_edit(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    score: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    audio_path: Optional[Any] = None,
    semantic_index: Optional[Any] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    extra = _index_arg(semantic_index, config, videos)
    current_score = score or score_edit(plan, videos, rhythm, audio_path=audio_path, config=config, **extra)
    updated = copy.deepcopy(plan)
    original = copy.deepcopy(plan)
    actions: list[dict[str, Any]] = []
    updated, flash_actions = drop_spikes(updated, videos, current_score, config, **extra)
    actions.extend(flash_actions)
    updated, snap_actions = _snap_offbeat_cuts(updated, rhythm, config)
    actions.extend(snap_actions)
    updated, replace_actions = _replace_weak_joins(updated, videos, current_score, config, **extra)
    actions.extend(replace_actions)
    updated = restore_locked_clips(updated, original, locked_from_config(config))
    _reindex(updated)
    return updated, actions


def _index_arg(
    semantic_index: Optional[Any],
    config: Optional[dict[str, Any]],
    videos: list[dict[str, Any]],
) -> dict[str, Any]:
    if semantic_index is None:
        semantic_index = load_semantic_index(config, videos)
    return {} if semantic_index is None else {"semantic_index": semantic_index}


def locked_from_config(config: Optional[dict[str, Any]]) -> set[int]:
    review = (config or {}).get("review") or {}
    locked = {int(item) for item in review.get("locked") or []}
    for item in review.get("clips") or []:
        if isinstance(item, dict) and item.get("locked"):
            locked.add(int(item.get("index") or 0))
    return locked


def restore_locked_clips(
    plan: dict[str, Any],
    original: dict[str, Any],
    locked: set[int],
) -> dict[str, Any]:
    if not locked:
        return plan
    clips = [dict(item) for item in plan.get("clips") or []]
    source = original.get("clips") or []
    for index in locked:
        if 0 <= index < len(clips) and index < len(source):
            clips[index] = dict(source[index])
            clips[index]["index"] = index
    updated = dict(plan)
    updated["clips"] = clips
    return updated


def drop_spikes(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    score: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
    semantic_index: Optional[Any] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    islands = list((score or {}).get("flash_islands") or [])
    if not islands:
        return plan, []
    extra = _index_arg(semantic_index, config, videos)
    catalog = _scene_lookup(videos)
    clips = [dict(item) for item in plan.get("clips") or []]
    actions = []
    for island in islands:
        index = _clip_index_at(clips, float(island.get("start") or 0.0))
        if index is None or index in locked_from_config(config):
            continue
        clip = clips[index]
        scene = catalog.get((str(clip["video_id"]), int(clip["scene_id"])))
        if scene is None:
            continue
        shifted = _shift_away_from_flash(clip, island, scene)
        if shifted is not None and scene.get("text_samples") and _stored_window_has_text(
            scene["text_samples"],
            float(shifted["source_start"]),
            float(shifted["source_duration"]),
            _subtitle_bands(config),
        ):
            shifted = None
        if shifted is None:
            replacement = _best_replacement(clips, index, videos, config, avoid_flash=True, **extra)
            if replacement is None:
                continue
            clips[index] = replacement
            actions.append(
                {
                    "op": "replace_clip",
                    "index": index,
                    "reason": "flash_island",
                    "video_id": replacement["video_id"],
                    "scene_id": replacement["scene_id"],
                }
            )
            continue
        clips[index] = shifted
        actions.append(
            {
                "op": "shift_source",
                "index": index,
                "reason": "flash_island",
                "source_start": shifted["source_start"],
            }
        )
    updated = dict(plan)
    updated["clips"] = clips
    return updated, actions


def replace_clip(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    index: int,
    video_id: str,
    scene_id: int,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    clips = [dict(item) for item in plan.get("clips") or []]
    if index < 0 or index >= len(clips):
        raise EditSchemaError("clip index out of range")
    catalog = _scene_lookup(videos)
    scene = catalog.get((str(video_id), int(scene_id)))
    if scene is None:
        raise EditSchemaError("clip refers to an unknown scene")
    clips[index] = _clip_from_scene(clips[index], scene, config)
    updated = dict(plan)
    updated["clips"] = clips
    _reindex(updated)
    return updated


def resize_clip(
    plan: dict[str, Any],
    rhythm: dict[str, Any],
    index: int,
    timeline_end: float,
) -> dict[str, Any]:
    clips = [dict(item) for item in plan.get("clips") or []]
    if index < 0 or index >= len(clips) - 1:
        raise EditSchemaError("clip index out of range")
    duration = float(plan.get("audio_duration") or rhythm.get("duration") or 0.0)
    anchors = _anchors(rhythm, duration)
    snapped = _nearest(anchors, float(timeline_end)) if anchors else float(timeline_end)
    min_clip = 0.8
    start = float(clips[index]["timeline_start"])
    next_end = float(clips[index + 1]["timeline_end"])
    if snapped < start + min_clip or snapped > next_end - min_clip:
        raise EditSchemaError("resized clip is too short")
    clips[index]["timeline_end"] = round(snapped, 3)
    clips[index]["source_duration"] = round(snapped - start, 3)
    clips[index + 1]["timeline_start"] = round(snapped, 3)
    clips[index + 1]["source_duration"] = round(float(clips[index + 1]["timeline_end"]) - snapped, 3)
    updated = dict(plan)
    updated["clips"] = clips
    _reindex(updated)
    return updated


def _replace_weak_joins(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    score: dict[str, Any],
    config: Optional[dict[str, Any]],
    semantic_index: Optional[Any] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    weak = [item for item in score.get("issues") or [] if item.get("kind") == "weak_continuity"]
    if not weak:
        return plan, []
    clips = [dict(item) for item in plan.get("clips") or []]
    actions = []
    used = {(str(clip["video_id"]), int(clip["scene_id"])) for clip in clips}
    for issue in weak[:3]:
        index = int(issue.get("index") or 0)
        if index <= 0 or index >= len(clips) or index in locked_from_config(config):
            continue
        replacement = _best_replacement(clips, index, videos, config, used=used, semantic_index=semantic_index)
        if replacement is None:
            continue
        previous_key = (str(clips[index]["video_id"]), int(clips[index]["scene_id"]))
        used.discard(previous_key)
        used.add((str(replacement["video_id"]), int(replacement["scene_id"])))
        clips[index] = replacement
        actions.append(
            {
                "op": "replace_clip",
                "index": index,
                "reason": "weak_continuity",
                "video_id": replacement["video_id"],
                "scene_id": replacement["scene_id"],
            }
        )
    updated = dict(plan)
    updated["clips"] = clips
    return updated, actions


def _snap_offbeat_cuts(
    plan: dict[str, Any],
    rhythm: dict[str, Any],
    config: Optional[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    duration = float(plan.get("audio_duration") or rhythm.get("duration") or 0.0)
    anchors = _anchors(rhythm, duration)
    if not anchors:
        return plan, []
    tolerance = float(((config or {}).get("timeline_qa") or {}).get("beat_tolerance_sec", 0.08))
    locked = locked_from_config(config)
    clips = [dict(item) for item in plan.get("clips") or []]
    actions = []
    for index in range(1, len(clips)):
        if index in locked or (index - 1) in locked:
            continue
        stamp = float(clips[index]["timeline_start"])
        nearest = _nearest(anchors, stamp)
        if abs(nearest - stamp) <= tolerance:
            continue
        previous_start = float(clips[index - 1]["timeline_start"])
        current_end = float(clips[index]["timeline_end"])
        if nearest < previous_start + 0.8 or nearest > current_end - 0.8:
            continue
        clips[index - 1]["timeline_end"] = round(nearest, 3)
        clips[index - 1]["source_duration"] = round(nearest - previous_start, 3)
        clips[index]["timeline_start"] = round(nearest, 3)
        clips[index]["source_duration"] = round(current_end - nearest, 3)
        actions.append({"op": "resize_clip", "index": index - 1, "reason": "offbeat_cut", "timeline_end": round(nearest, 3)})
    updated = dict(plan)
    updated["clips"] = clips
    return updated, actions


def _shift_away_from_flash(
    clip: dict[str, Any],
    island: dict[str, Any],
    scene: dict[str, Any],
) -> Optional[dict[str, Any]]:
    source_start = float(clip["source_start"])
    source_duration = float(clip["source_duration"])
    relative = float(island.get("start") or 0.0) - float(clip["timeline_start"])
    flash_start = source_start + max(0.0, relative)
    flash_end = flash_start + max(0.04, float(island.get("end") or flash_start) - float(island.get("start") or flash_start))
    scene_start = float(scene["start_time"])
    scene_end = float(scene["end_time"])
    candidates = []
    after = flash_end + 0.02
    before = flash_start - source_duration - 0.02
    if after + source_duration <= scene_end + 0.05:
        candidates.append(after)
    if before >= scene_start - 0.05:
        candidates.append(max(scene_start, before))
    if not candidates:
        return None
    chosen = min(candidates, key=lambda item: abs(item - source_start))
    if abs(chosen - source_start) < 0.02:
        return None
    updated = dict(clip)
    updated["source_start"] = round(chosen, 3)
    return updated


def _best_replacement(
    clips: list[dict[str, Any]],
    index: int,
    videos: list[dict[str, Any]],
    config: Optional[dict[str, Any]],
    used: Optional[set[tuple[str, int]]] = None,
    avoid_flash: bool = False,
    semantic_index: Optional[Any] = None,
) -> Optional[dict[str, Any]]:
    current = clips[index]
    need = float(current["timeline_end"]) - float(current["timeline_start"])
    used = used or {(str(clip["video_id"]), int(clip["scene_id"])) for clip in clips}
    previous = clips[index - 1] if index > 0 else None
    following = clips[index + 1] if index + 1 < len(clips) else None
    best = None
    best_score = float("-inf")
    blend = semantic_blend(config) if semantic_index is not None else 0.0
    duplicates = None
    duplicate_penalty = _duplicate_penalty(config) if semantic_index is not None else 0.0
    if duplicate_penalty:
        duplicates = _NearDuplicates(semantic_index)
        for position, clip in enumerate(clips):
            if position != index:
                duplicates.add(semantic_index.row(clip.get("video_id"), clip.get("scene_id")))
    bands = None
    for scene in _candidate_scenes(videos):
        key = (scene["video_id"], int(scene["scene_id"]))
        if key in used and key != (str(current["video_id"]), int(current["scene_id"])):
            continue
        if key == (str(current["video_id"]), int(current["scene_id"])):
            continue
        if scene["scene_duration"] + 0.05 < need * 0.85:
            continue
        if _repeats(scene, clips, index, config):
            continue
        if scene.get("text_samples"):
            if bands is None:
                bands = _subtitle_bands(config)
            if not _place_clear(_clip_from_scene(current, scene, avoid_text=False), scene, bands):
                continue
        score = float(scene.get("visual_score") or 0.5)
        if "text_score" in scene:
            score -= _small_text_penalty(scene, config)
        if duplicates is not None and duplicates.hit(semantic_index.row(scene["video_id"], scene["scene_id"])):
            score -= duplicate_penalty
        if previous is not None:
            similarity = cosine_similarity(previous.get("vector"), scene.get("vector"))
            if blend > 0:
                similarity = blend_similarity(similarity, semantic_index, previous, scene, blend)
            if similarity is not None:
                same = str(previous.get("section") or "") == str(current.get("section") or "")
                score += similarity if same else (1.0 - similarity) * 0.6
        if following is not None:
            similarity = cosine_similarity(scene.get("vector"), following.get("vector"))
            if blend > 0:
                similarity = blend_similarity(similarity, semantic_index, scene, following, blend)
            if similarity is not None:
                same = str(current.get("section") or "") == str(following.get("section") or "")
                score += 0.8 * (similarity if same else (1.0 - similarity) * 0.6)
        if avoid_flash:
            score += 0.05
        if score > best_score:
            best_score = score
            best = scene
    if best is None:
        return None
    return _clip_from_scene(current, best, config)


def _place_clear(clip: dict[str, Any], scene: dict[str, Any], bands: tuple) -> bool:
    """Shift a clip off stored text inside its scene. False when no clear stretch exists."""
    moved = _clear_start(
        scene["text_samples"],
        float(clip["window_start"]),
        float(clip["window_end"]),
        float(clip["source_start"]),
        float(clip["source_duration"]),
        bands,
    )
    if moved is None:
        return False
    clip["source_start"] = round(moved, 3)
    return True


def _clip_from_scene(
    clip: dict[str, Any],
    scene: dict[str, Any],
    config: Optional[dict[str, Any]] = None,
    avoid_text: bool = True,
) -> dict[str, Any]:
    need = float(clip["timeline_end"]) - float(clip["timeline_start"])
    source_start = float(scene["start_time"])
    if float(scene["scene_duration"]) > need:
        source_start = float(scene["start_time"]) + (float(scene["scene_duration"]) - need) / 2
    window_start = max(float(scene.get("window_start") or 0.0), float(scene["start_time"]))
    window_end = min(float(scene.get("window_end") or scene["end_time"]), float(scene["end_time"]))
    if source_start + need > window_end:
        source_start = max(window_start, window_end - need)
    source_start = max(source_start, float(scene["start_time"]))
    available = max(0.0, min(float(scene["end_time"]), window_end) - source_start)
    source_duration = need if available + 0.04 >= need else available
    updated = dict(clip)
    updated["video_id"] = scene["video_id"]
    updated["video_path"] = scene["video_path"]
    updated["scene_id"] = int(scene["scene_id"])
    updated["source_start"] = round(max(source_start, 0.0), 3)
    updated["source_duration"] = round(source_duration, 3)
    updated["playback_rate"] = 1.0 if source_duration + 0.04 >= need else round(source_duration / need, 4)
    updated["window_start"] = window_start
    updated["window_end"] = window_end
    updated["caption"] = scene.get("caption") or ""
    updated["vector"] = scene.get("vector")
    if avoid_text and scene.get("text_samples"):
        _place_clear(updated, scene, _subtitle_bands(config))
    return updated


def _candidate_scenes(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pool = []
    for video in videos:
        window = video.get("content_window") or {}
        video_duration = float((video.get("info") or {}).get("duration") or 0.0)
        split_scenes: list[dict[str, Any]] = []
        for original_scene in video.get("scenes") or []:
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
                or scene.get("has_text")
                or scene.get("static")
                or scene.get("material_status") == "excluded"
            ):
                continue
            extra: dict[str, Any] = {}
            samples = _stored_text(scene)
            if any(sample.get("boxes") for sample in samples):
                extra["text_samples"] = samples
            if scene.get("text_method") == "ppocr" and scene.get("text_score"):
                extra["text_method"] = "ppocr"
                extra["text_score"] = scene["text_score"]
            pool.append(
                {
                    "video_id": str(video.get("id")),
                    "video_path": str(video.get("path") or ""),
                    "scene_id": int(scene["id"]),
                    "start_time": float(scene["start_time"]),
                    "end_time": float(scene["end_time"]),
                    "scene_duration": float(scene.get("duration") or (float(scene["end_time"]) - float(scene["start_time"]))),
                    "visual_score": float(scene.get("visual_score") or 0.5),
                    "caption": str(scene.get("caption") or ""),
                    "signature": scene.get("signature"),
                    "scene_group": scene.get("scene_group"),
                    "vector": scene.get("vector"),
                    "window_start": max(float(window.get("start") or 0.0), float(scene["start_time"])),
                    "window_end": min(
                        float(window.get("end") or video_duration or scene["end_time"]),
                        float(scene["end_time"]),
                    ),
                    "id": int(scene["id"]),
                    **extra,
                }
            )
    return pool


def _scene_lookup(videos: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(item["video_id"], int(item["scene_id"])): item for item in _candidate_scenes(videos)}


def _repeats(
    scene: dict[str, Any],
    clips: list[dict[str, Any]],
    index: int,
    config: Optional[dict[str, Any]],
) -> bool:
    lookup_videos_scene = scene
    for clip_index, clip in enumerate(clips):
        if clip_index == index:
            continue
        other = {
            "id": clip.get("scene_id"),
            "signature": clip.get("signature"),
            "start_time": clip.get("source_start"),
        }
        if scenes_are_duplicate(lookup_videos_scene, other, scene["video_id"], str(clip.get("video_id"))):
            return True
        if scene.get("scene_group") is not None and clip.get("scene_group") == scene.get("scene_group") and clip.get("video_id") == scene["video_id"]:
            return True
    return False


def _clip_index_at(clips: list[dict[str, Any]], stamp: float) -> Optional[int]:
    for index, clip in enumerate(clips):
        if float(clip["timeline_start"]) - 0.02 <= stamp <= float(clip["timeline_end"]) + 0.02:
            return index
    return None


def filled_beat_times(rhythm: dict[str, Any], duration: float) -> list[float]:
    beats = sorted({round(float(item), 3) for item in rhythm.get("beat_times") or [] if 0 <= float(item) <= duration + 0.05})
    interval = float(rhythm.get("beat_interval") or 0.0)
    if interval <= 0 and rhythm.get("bpm"):
        interval = 60.0 / float(rhythm["bpm"])
    if interval <= 0:
        return beats
    points = [0.0, *beats, float(duration or 0.0)]
    filled = list(beats)
    for start, end in zip(points, points[1:]):
        gap = end - start
        if gap <= interval * 1.6:
            continue
        steps = max(1, int(round(gap / interval)))
        for index in range(1, steps):
            stamp = start + gap * index / steps
            if 0 < stamp < duration:
                filled.append(stamp)
    return sorted({round(item, 3) for item in filled})


def _anchors(rhythm: dict[str, Any], duration: float) -> list[float]:
    beats = filled_beat_times(rhythm, duration)
    onsets = [float(item) for item in rhythm.get("onset_times") or [] if 0 <= float(item) <= duration + 0.05]
    return sorted(set(round(item, 3) for item in beats + onsets))


def _nearest(anchors: list[float], stamp: float) -> float:
    return min(anchors, key=lambda item: abs(item - stamp))


def _reindex(plan: dict[str, Any]) -> None:
    clips = []
    for index, clip in enumerate(plan.get("clips") or []):
        item = dict(clip)
        item["index"] = index
        clips.append(item)
    plan["clips"] = clips
    plan["clip_count"] = len(clips)
