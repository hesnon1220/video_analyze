"""Save review edits as drafts and resolve footage only when rendering."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from auto_amv.core.project_io import read_json, write_json
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline.edit_schema import ALLOWED_TRANSITIONS, EditSchemaError, validate_edit
from auto_amv.pipeline.overrides import (
    SPEED_MAX,
    SPEED_MIN,
    apply_scene_overrides,
    handle_seconds,
)
from auto_amv.pipeline.similarity import scenes_are_duplicate

DRAFT_FLAGS = ("draft_head", "draft_tail", "draft_source")


def timecode(value: Any) -> str:
    try:
        seconds = max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        seconds = 0.0
    if not math.isfinite(seconds):
        seconds = 0.0
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - minutes * 60:05.2f}"


def location(index: int, clip: Optional[dict[str, Any]] = None) -> str:
    if not clip:
        return f"第 {index + 1} 段"
    start = clip.get("timeline_start", clip.get("start", 0))
    end = clip.get("timeline_end", clip.get("end", 0))
    return f"第 {index + 1} 段（{timecode(start)}–{timecode(end)}）"


def conflict(
    index: int,
    clip: dict[str, Any],
    reason: str,
    segment_id: Optional[str] = None,
    locked: bool = False,
) -> dict[str, Any]:
    return {
        "index": index,
        "segment_id": segment_id or clip.get("segment_id"),
        "start": float(clip.get("timeline_start", clip.get("start", 0)) or 0),
        "end": float(clip.get("timeline_end", clip.get("end", 0)) or 0),
        "locked": locked,
        "reason": reason,
    }


def conflict_message(conflicts: list[dict[str, Any]], prefix: str = "以下段落無法完成剪輯") -> str:
    parts = [
        f"{location(int(item['index']), item)}：{item.get('reason') or '請調整這一段'}"
        for item in conflicts
    ]
    return f"{prefix}。" + "；".join(parts)


def _number(value: Any, index: int, clip: dict[str, Any], label: str) -> float:
    from auto_amv.api.review import ReviewError

    try:
        if isinstance(value, bool):
            raise ValueError()
        result = float(value)
        if not math.isfinite(result):
            raise ValueError()
        return result
    except (TypeError, ValueError, OverflowError):
        raise ReviewError(f"{location(index, clip)}：{label}格式無效") from None


def apply_draft_edits(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    edits: list[dict[str, Any]],
    locked: Optional[set[int]] = None,
    raw_videos: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    from auto_amv.api.review import ReviewError
    from auto_amv.pipeline.refine import resize_clip

    updated = deepcopy(plan)
    frozen = locked or set()
    catalog = edit.catalog_of(videos)
    raw_catalog = edit.catalog_of(raw_videos or videos)

    def fail(index: int, message: str) -> None:
        clips = updated.get("clips") or []
        clip = clips[index] if 0 <= index < len(clips) else None
        raise ReviewError(f"{location(index, clip)}：{message}")

    for item in edits:
        if not isinstance(item, dict) or item.get("index") is None:
            raise ReviewError("剪輯修改缺少片段編號")
        try:
            index = edit.integer(item["index"], "片段編號")
        except ValueError:
            raise ReviewError("剪輯修改的片段編號格式無效") from None
        clips = updated.get("clips") or []
        if index < 0 or index >= len(clips):
            raise ReviewError(f"第 {index + 1} 段：片段超出範圍")
        replacing = item.get("video_id") is not None and item.get("scene_id") is not None
        trimming = any(item.get(key) is not None for key in ("source_start", "source_duration", "source_end"))
        resizing = item.get("timeline_end") is not None
        if (replacing or trimming or resizing) and index in frozen:
            fail(index, "這段已鎖定，不能改")

        if resizing:
            if index + 1 < len(clips) and index + 1 in frozen:
                fail(index + 1, "下一段已鎖定，不能改這個切點")
            end = _number(item["timeline_end"], index, clips[index], "結束時間")
            try:
                updated = resize_clip(updated, rhythm, index, end)
            except EditSchemaError:
                fail(index, "調整後的片段太短或切點超出範圍")
            for changed in (index, index + 1):
                updated["clips"][changed]["draft_source"] = True

        clips = updated["clips"]
        clip = dict(clips[index])
        if replacing:
            try:
                scene_id = edit.integer(item["scene_id"], "鏡頭編號")
            except ValueError:
                fail(index, "鏡頭編號格式無效")
            key = (str(item["video_id"]), scene_id)
            entry = catalog.get(key) or raw_catalog.get(key)
            if entry is None:
                fail(index, "找不到這個來源鏡頭")
            video, scene = entry
            parts = edit.material_ranges(scene)
            need = float(clip["timeline_end"]) - float(clip["timeline_start"])
            part = max(parts, key=lambda value: value["end_time"] - value["start_time"])
            start, end = float(part["start_time"]), float(part["end_time"])
            take = min(need, max(0.001, end - start))
            source = start + max(0.0, (end - start - take) / 2)
            clip.update(
                {
                    "video_id": key[0],
                    "video_path": str(video.get("path") or ""),
                    "scene_id": key[1],
                    "source_start": round(max(0.0, source), 3),
                    "source_duration": round(take, 3),
                    "playback_rate": round(take / need, 4) if need > 0 else 1.0,
                    "window_start": round(start, 3),
                    "window_end": round(end, 3),
                    "caption": str(scene.get("caption") or ""),
                    "vector": scene.get("vector"),
                    "draft_source": True,
                }
            )

        if item.get("source_start") is not None:
            clip["source_start"] = _number(item["source_start"], index, clip, "來源開始時間")
        if item.get("source_duration") is not None:
            clip["source_duration"] = _number(item["source_duration"], index, clip, "來源長度")
        elif item.get("source_end") is not None:
            clip["source_duration"] = _number(item["source_end"], index, clip, "來源結束時間") - float(
                clip.get("source_start") or 0.0
            )
        if trimming:
            clip["draft_source"] = True
            need = float(clip["timeline_end"]) - float(clip["timeline_start"])
            if need > 0:
                clip["playback_rate"] = round(float(clip["source_duration"]) / need, 4)

        if item.get("transition") is not None:
            transition = str(item.get("transition") or "cut").strip().lower() or "cut"
            if transition not in ALLOWED_TRANSITIONS:
                fail(index, "不支援的轉場")
            clip["transition"] = transition
            clip["manual_transition"] = True
            clip["draft_head"] = index > 0 and transition == "dissolve"
            if index > 0:
                clips[index - 1] = dict(clips[index - 1])
                clips[index - 1]["draft_tail"] = transition == "dissolve"

        if replacing or trimming:
            clip["manual_source"] = True

        if replacing or trimming or resizing:
            if index > 0 and clip.get("transition") == "dissolve":
                clip["draft_head"] = True
            if index + 1 < len(clips) and clips[index + 1].get("transition") == "dissolve":
                clip["draft_tail"] = True
        clips[index] = clip

    if edits:
        updated["draft_pending"] = True
    return updated


def _fit_range(
    start: float,
    end: float,
    need: float,
    head: float,
    tail: float,
    preferred: Optional[float] = None,
    preferred_duration: Optional[float] = None,
) -> Optional[tuple[float, float, float]]:
    left = start + head
    right = end - tail
    if preferred is not None and preferred_duration is not None and need > 0:
        rate = preferred_duration / need
        if (
            preferred >= left - 0.002
            and preferred + preferred_duration <= right + 0.002
            and preferred >= start - 0.002
            and preferred + preferred_duration <= end + 0.002
            and SPEED_MIN - 0.001 <= rate <= SPEED_MAX + 0.001
        ):
            return preferred, preferred_duration, rate
    return edit._fit(left, right, need, preferred)


def missing_dissolve_handles(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[int, set[str]]:
    """Find every crossfade the renderer would skip, including untouched ones."""
    from auto_amv.pipeline import composer

    clips = [dict(clip) for clip in plan.get("clips") or []]
    catalog = edit.catalog_of(videos)
    render = config.get("render") or {}
    configured = render.get("fps", "source")
    try:
        fps = float(configured)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        fps = 24000 / 1001.0
    handle_limit = float(render.get("crossfade_handle_sec", 3.0))
    dissolve_sec = float(render.get("crossfade_sec", 0.5))

    available: list[tuple[float, float]] = []
    for clip in clips:
        start = float(clip.get("source_start") or 0.0)
        end = start + float(clip.get("source_duration") or 0.0)
        head = max(0.0, start - float(clip.get("window_start") or 0.0))
        tail = max(0.0, float(clip.get("window_end") or (end + handle_limit)) - end)
        entry = catalog.get(edit.key_of(clip))
        if entry is not None:
            scene = entry[1]
            part_index = edit.clip_part(clip, scene)
            if part_index is None:
                # A clip that crosses an internal cut has no usable handle.
                head = 0.0
                tail = 0.0
            else:
                part = edit.material_ranges(scene)[part_index]
                head = min(head, max(0.0, start - float(part["start_time"])))
                tail = min(tail, max(0.0, float(part["end_time"]) - end))
        available.append((head, tail))

    result: dict[int, set[str]] = {}
    for index in range(1, len(clips)):
        if str(clips[index].get("transition") or "cut") != "dissolve":
            continue
        # Check the actual material boundaries as well as the stored windows.
        pair = [dict(clips[index - 1]), dict(clips[index])]
        previous_end = float(pair[0].get("source_start") or 0.0) + float(pair[0].get("source_duration") or 0.0)
        pair[0]["window_end"] = previous_end + available[index - 1][1]
        current_start = float(pair[1].get("source_start") or 0.0)
        pair[1]["window_start"] = current_start - available[index][0]
        tail, head = composer._dissolve_handles(pair, 1, fps, handle_limit, dissolve_sec)
        if tail > 0 and head > 0:
            continue
        full_head, _ = handle_seconds(clips, index, config)
        if available[index - 1][1] + 0.002 < full_head:
            result.setdefault(index - 1, set()).add("tail")
        if available[index][0] + 0.002 < full_head:
            result.setdefault(index, set()).add("head")
        # Short timeline clips cannot crossfade even when source handles exist.
        fade = max(dissolve_sec, 0.2)
        for side in (index - 1, index):
            length = float(clips[side]["timeline_end"]) - float(clips[side]["timeline_start"])
            if length + 0.001 < fade * 2:
                result.setdefault(index, set()).add("head")
    return result


def resolve_draft(directory: Path, config: dict[str, Any]) -> dict[str, Any]:
    from auto_amv.api.review import load_raw_videos, load_rhythm, locked_indexes

    work = directory / "work"
    plan = read_json(work / "edit_decision.json", {}) or {}
    if not plan.get("clips"):
        return plan
    if not plan.get("draft_pending") and not any(
        clip.get("transition") == "dissolve" for clip in plan.get("clips") or []
    ):
        return plan
    videos = apply_scene_overrides(load_raw_videos(directory), edit.applied_materials(directory))
    missing = missing_dissolve_handles(plan, videos, config)
    if not plan.get("draft_pending") and not missing:
        return plan
    rhythm = load_rhythm(directory)
    cuts = edit.get_cuts(directory, persist=False)
    segments = cuts.get("applied_segments") or cuts.get("segments") or []
    catalog = edit.catalog_of(videos)
    clips = [dict(clip) for clip in plan.get("clips") or []]
    locked = locked_indexes(directory)
    render = config.get("render") or {}
    fade = max(float(render.get("crossfade_sec", 0.5)), 0.2)
    stored_text = edit._StoredText(config)

    # A clip shorter than two fades cannot crossfade. Drop that dissolve and continue.
    for index in range(1, len(clips)):
        if str(clips[index].get("transition") or "cut") != "dissolve":
            continue
        if any(
            float(clips[side]["timeline_end"]) - float(clips[side]["timeline_start"]) + 0.001 < fade * 2
            for side in (index - 1, index)
        ):
            clips[index]["transition"] = "cut"
            clips[index].pop("manual_transition", None)
    missing = missing_dissolve_handles({**plan, "clips": clips}, videos, config)

    def segment_of(index: int) -> dict[str, Any]:
        return segments[index] if index < len(segments) else {}

    def is_locked(index: int) -> bool:
        return index in locked or bool(segment_of(index).get("locked"))

    def make_conflict(index: int, reason: str) -> dict[str, Any]:
        return conflict(index, clips[index], reason, segment_of(index).get("id"), is_locked(index))

    handles: list[tuple[float, float]] = []
    conflicts: dict[int, dict[str, Any]] = {}
    for index, clip in enumerate(clips):
        head, tail = handle_seconds(clips, index, config)
        if "head" in missing.get(index, set()):
            clip["draft_head"] = True
        if "tail" in missing.get(index, set()):
            clip["draft_tail"] = True
        # Adjusting one side must preserve the crossfade on the other side.
        if clip.get("draft_head") or clip.get("draft_tail"):
            clip["draft_head"] = head > 0
            clip["draft_tail"] = tail > 0
        if not clip.get("draft_head"):
            head = 0.0
        if not clip.get("draft_tail"):
            tail = 0.0
        handles.append((head, tail))

    def usable(index: int, clip: dict[str, Any]) -> bool:
        entry = catalog.get(edit.key_of(clip))
        if entry is None:
            return False
        scene = entry[1]
        if scene.get("interstitial") or scene.get("static"):
            return False
        if edit.clip_part(clip, scene) is None:
            return False
        if not edit._preference_matches(segment_of(index), *edit.key_of(clip)):
            return False
        try:
            need = float(clip["timeline_end"]) - float(clip["timeline_start"])
            duration = float(clip["source_duration"])
            rate = float(clip.get("playback_rate") or 1.0)
        except (KeyError, TypeError, ValueError):
            return False
        if need <= 0 or duration <= 0:
            return False
        if not SPEED_MIN - 0.001 <= rate <= SPEED_MAX + 0.001:
            return False
        if clip.get("draft_source") and not SPEED_MIN - 0.001 <= duration / need <= SPEED_MAX + 0.001:
            return False
        return True

    def has_handles(clip: dict[str, Any], head: float, tail: float) -> bool:
        start = float(clip.get("source_start") or 0.0)
        end = start + float(clip.get("source_duration") or 0.0)
        window_start = float(clip.get("window_start") or 0.0)
        window_end = float(clip.get("window_end") or end)
        if head and (start - window_start + 0.002 < head):
            return False
        if tail and (window_end - end + 0.002 < tail):
            return False
        return True

    def fit_scene(
        index: int,
        video_id: str,
        scene_id: int,
        head: float,
        tail: float,
        same_scene: bool,
    ) -> Optional[dict[str, Any]]:
        clip = clips[index]
        entry = catalog.get((video_id, scene_id))
        if entry is None:
            return None
        video, scene = entry
        if (
            scene.get("material_status") == "excluded"
            or scene.get("interstitial")
            or scene.get("static")
        ):
            return None
        need = float(clip["timeline_end"]) - float(clip["timeline_start"])
        parts = list(enumerate(edit.material_ranges(scene)))
        if same_scene:
            current_part = edit.clip_part(clip, scene)
            if current_part is not None:
                parts.sort(key=lambda pair: pair[0] != current_part)
        fallback = None
        for _, part in parts:
            start, end = float(part["start_time"]), float(part["end_time"])
            preferred = float(clip.get("source_start") or 0.0) if same_scene else None
            preferred_duration = float(clip.get("source_duration") or 0.0) if same_scene else None
            fitted = _fit_range(start, end, need, head, tail, preferred, preferred_duration)
            if fitted is None:
                continue
            clear = True
            if not (same_scene and (clip.get("manual_source") or clip.get("draft_source"))):
                fitted, clear = stored_text.place(scene, start + head, end - tail, fitted)
            source, take, rate = fitted
            result = dict(clip)
            result.update(
                {
                    "source_start": source,
                    "source_duration": take,
                    "playback_rate": round(rate, 4),
                    "window_start": round(start, 3),
                    "window_end": round(end, 3),
                }
            )
            if not same_scene:
                result.update(
                    {
                        "video_id": video_id,
                        "video_path": str(video.get("path") or ""),
                        "scene_id": scene_id,
                        "caption": str(scene.get("caption") or ""),
                        "vector": scene.get("vector"),
                    }
                )
            if clear:
                return result
            fallback = fallback or result
        return fallback

    def conflicts_with(candidate: dict[str, Any], chosen: dict[str, Any]) -> bool:
        key = edit.key_of(candidate)
        other_key = edit.key_of(chosen)
        entry = catalog.get(key)
        other_entry = catalog.get(other_key)
        if entry is None or other_entry is None:
            return False
        scene, other = entry[1], other_entry[1]
        if key == other_key:
            part = edit.clip_part(candidate, scene)
            other_part = edit.clip_part(chosen, other)
            return part is None or other_part is None or part == other_part
        if key[0] == other_key[0]:
            group = scene.get("scene_group")
            if group is not None and other.get("scene_group") is not None and int(group) == int(other["scene_group"]):
                return True
            left = float(candidate["source_start"])
            right = left + float(candidate["source_duration"])
            other_left = float(chosen["source_start"])
            other_right = other_left + float(chosen["source_duration"])
            if min(right, other_right) - max(left, other_left) > 0.05:
                return True
        return scenes_are_duplicate(scene, other, key[0], other_key[0], config)

    def compatible(candidate: dict[str, Any], selected: dict[int, dict[str, Any]]) -> bool:
        return not any(conflicts_with(candidate, chosen) for chosen in selected.values())

    proposals: dict[int, dict[str, Any]] = {}
    reasons: dict[int, str] = {}
    for index, clip in enumerate(clips):
        head, tail = handles[index]
        current = dict(clip)
        if current.get("draft_source"):
            need = float(current["timeline_end"]) - float(current["timeline_start"])
            duration = float(current.get("source_duration") or 0.0)
            if need > 0 and duration > 0:
                current["playback_rate"] = round(duration / need, 4)

        valid = usable(index, current)
        handle_check = current
        if valid and (head or tail):
            entry = catalog[edit.key_of(current)]
            part_index = edit.clip_part(current, entry[1])
            if part_index is not None:
                part = edit.material_ranges(entry[1])[part_index]
                expanded = dict(current)
                expanded["window_start"] = round(float(part["start_time"]), 3)
                expanded["window_end"] = round(float(part["end_time"]), 3)
                handle_check = expanded
                if has_handles(expanded, head, tail):
                    current = expanded
        if valid and has_handles(handle_check, head, tail):
            proposals[index] = current
            continue

        if head or tail:
            reasons[index] = "來源長度不足以保留轉場所需畫面，請換畫面、調整切點或更換轉場"
        else:
            reasons[index] = "來源長度不夠或素材不可用，請換畫面或調整切點"
        if is_locked(index):
            # Keep the locked shot. An unsupported dissolve is dropped after placement.
            if valid:
                proposals[index] = handle_check
            continue
        fitted = fit_scene(index, *edit.key_of(clip), head, tail, same_scene=True)
        if fitted is not None and edit._preference_matches(segment_of(index), *edit.key_of(fitted)):
            proposals[index] = fitted

    def priority(index: int) -> tuple[int, int]:
        segment = segment_of(index)
        if is_locked(index):
            return 0, index
        if segment.get("preferred_scene_id") is not None:
            return 1, index
        if clips[index].get("draft_source"):
            return 2, index
        return 3, index

    selected: dict[int, dict[str, Any]] = {}
    unresolved: list[int] = []
    for index in sorted(proposals, key=priority):
        proposal = proposals[index]
        duplicate = next(
            (other for other, chosen in selected.items() if conflicts_with(proposal, chosen)),
            None,
        )
        if duplicate is None:
            selected[index] = proposal
        else:
            reasons[index] = f"畫面與第 {duplicate + 1} 段重複，請換畫面"
            unresolved.append(index)
    unresolved.extend(index for index in range(len(clips)) if index not in proposals)

    candidates = []
    for (video_id, scene_id), (_, scene) in catalog.items():
        if (
            scene.get("material_status") == "excluded"
            or scene.get("interstitial")
            or scene.get("static")
        ):
            continue
        candidates.append((video_id, scene_id, scene))

    semantic = edit._semantic_index(config, videos, work) if unresolved else None
    blend = 0.0
    if semantic is not None:
        from auto_amv.pipeline.fit_score import blend_similarity, semantic_blend

        blend = semantic_blend(config)

    def search(index: int, head: float, tail: float) -> Optional[dict[str, Any]]:
        clip = clips[index]
        segment = segment_of(index)
        need = float(clip["timeline_end"]) - float(clip["timeline_start"])
        original = catalog.get(edit.key_of(clip))
        original_vector = original[1].get("vector") if original else None
        ranked = []
        for video_id, scene_id, scene in candidates:
            if (video_id, scene_id) == edit.key_of(clip):
                continue
            if not edit._preference_matches(segment, video_id, scene_id):
                continue
            longest = max(part["end_time"] - part["start_time"] for part in edit.material_ranges(scene))
            if longest + 0.001 < need * SPEED_MIN + head + tail:
                continue
            score = float(scene.get("visual_score") or 0.5)
            if longest + 0.001 >= need + head + tail:
                score += 1.0
            if scene.get("material_status") == "preferred":
                score += 2.0
            if blend > 0:
                from auto_amv.pipeline.vectors import cosine_similarity

                try:
                    similarity = cosine_similarity(original_vector, scene.get("vector"))
                except (TypeError, ValueError):
                    similarity = None
                similarity = blend_similarity(
                    similarity, semantic, clip, {"video_id": video_id, "scene_id": scene_id}, blend
                )
                if similarity is not None:
                    score += 0.5 * float(similarity)
            elif original_vector is not None and scene.get("vector") is not None:
                from auto_amv.pipeline.vectors import cosine_similarity

                try:
                    similarity = cosine_similarity(original_vector, scene.get("vector"))
                    if similarity is not None:
                        score += 0.5 * float(similarity)
                except (TypeError, ValueError):
                    pass
            penalty = edit._small_text_penalty(scene, config)
            if penalty:
                score -= penalty
            ranked.append((score, video_id, scene_id))
        ranked.sort(key=lambda item: -item[0])

        used_keys = {edit.key_of(chosen) for chosen in selected.values()}
        used_groups = set()
        for chosen in selected.values():
            entry = catalog.get(edit.key_of(chosen))
            if entry and entry[1].get("scene_group") is not None:
                used_groups.add((edit.key_of(chosen)[0], int(entry[1]["scene_group"])))

        for _, video_id, scene_id in ranked:
            scene = catalog[(video_id, scene_id)][1]
            if (video_id, scene_id) in used_keys and not scene.get("material_parts"):
                continue
            group = scene.get("scene_group")
            if group is not None and (video_id, int(group)) in used_groups:
                continue
            candidate = fit_scene(index, video_id, scene_id, head, tail, same_scene=False)
            if candidate is not None and compatible(candidate, selected):
                return candidate
        return None

    unresolved.sort(key=lambda index: (priority(index)[0], -(float(clips[index]["timeline_end"]) - float(clips[index]["timeline_start"]))))
    for index in unresolved:
        if index in conflicts:
            continue
        head, tail = handles[index]
        chosen = None
        if not is_locked(index):
            chosen = search(index, head, tail)
            if chosen is None and (head or tail):
                # A shorter dissolve is preferable to discarding the user's transition.
                short_head = min(head, 0.1)
                short_tail = min(tail, 0.1)
                local = fit_scene(index, *edit.key_of(clips[index]), short_head, short_tail, same_scene=True)
                if (
                    local is not None
                    and edit._preference_matches(segment_of(index), *edit.key_of(local))
                    and compatible(local, selected)
                ):
                    chosen = local
                if chosen is None:
                    chosen = search(index, short_head, short_tail)
            if chosen is None:
                # Keep a usable shot. The dissolve is dropped later if handles are still missing.
                local = fit_scene(index, *edit.key_of(clips[index]), 0.0, 0.0, same_scene=True)
                if (
                    local is not None
                    and edit._preference_matches(segment_of(index), *edit.key_of(local))
                    and compatible(local, selected)
                ):
                    chosen = local
                if chosen is None:
                    chosen = search(index, 0.0, 0.0)
        if chosen is None:
            reason = reasons.get(index, "找不到合適素材，請換畫面或調整切點")
            if is_locked(index):
                reason += "；這段已鎖定，請先解鎖"
            elif segment_of(index).get("preferred_scene_id") is not None:
                reason += "；這段已指定素材"
            conflicts[index] = make_conflict(index, reason)
        else:
            selected[index] = chosen

    if conflicts:
        ordered = [conflicts[index] for index in sorted(conflicts)]
        raise edit.EditConflict(conflict_message(ordered, "重新尋找畫面失敗，已保留保存的修改"), ordered, 409)

    result = deepcopy(plan)
    result["clips"] = []
    for index in range(len(clips)):
        clip = dict(selected[index])
        for flag in DRAFT_FLAGS:
            clip.pop(flag, None)
        result["clips"].append(clip)
    result.pop("draft_pending", None)
    remaining = missing_dissolve_handles(result, videos, config)
    if remaining:
        # Footage was already replaced or refit when that could keep the dissolve.
        # If the renderer still cannot crossfade, finish the cut instead of stopping.
        for index, sides in remaining.items():
            if "head" in sides and 0 <= index < len(result["clips"]):
                clip = result["clips"][index]
                if str(clip.get("transition") or "cut") == "dissolve":
                    clip["transition"] = "cut"
                    clip.pop("manual_transition", None)
            if "tail" in sides and index + 1 < len(result["clips"]):
                following = result["clips"][index + 1]
                if str(following.get("transition") or "cut") == "dissolve":
                    following["transition"] = "cut"
                    following.pop("manual_transition", None)
        remaining = missing_dissolve_handles(result, videos, config)
    if remaining:
        ordered = [
            conflict(
                index,
                result["clips"][index],
                "交叉淡化所需的前後畫面不足，請換畫面、調整切點或更換轉場",
                segment_of(index).get("id"),
                is_locked(index),
            )
            for index in sorted(remaining)
        ]
        raise edit.EditConflict(
            conflict_message(ordered, "無法完成交叉淡化，已保留保存的修改"),
            ordered,
            409,
        )
    try:
        return validate_edit(result, videos, float(rhythm.get("duration") or plan.get("audio_duration") or 0.0))
    except ValueError as exc:
        raise validation_conflict(exc, result, segments) from exc


def validation_conflict(
    exc: Exception,
    plan: dict[str, Any],
    segments: Optional[list[dict[str, Any]]] = None,
) -> edit.EditConflict:
    from auto_amv.api.review import public_review_error

    index = getattr(exc, "index", None)
    clips = plan.get("clips") or []
    message = public_review_error(exc)
    if isinstance(index, int) and 0 <= index < len(clips):
        segment_id = segments[index]["id"] if segments and index < len(segments) else None
        item = conflict(index, clips[index], message, segment_id)
        return edit.EditConflict(f"{location(index, clips[index])}：{message}", [item], 409)
    return edit.EditConflict(message, [], 409)


def save_resolved(directory: Path, config: dict[str, Any]) -> None:
    plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
    resolved = resolve_draft(directory, config)
    if resolved is not plan:
        write_json(directory / "work" / "edit_decision.json", resolved)
