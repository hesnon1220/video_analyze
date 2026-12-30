"""Replace marked clips and let the configured LLM review a rerender."""

from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.project_io import LOCK, read_json, write_json
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline.director import public_tags
from auto_amv.pipeline.edit_schema import validate_edit
from auto_amv.pipeline.overrides import SPEED_MIN, apply_scene_overrides, handle_seconds
from auto_amv.pipeline.planner import (
    _duplicate_penalty,
    _NearDuplicates,
    _same_section,
    _semantic_index,
    _small_text_penalty,
)
from auto_amv.pipeline.similarity import scenes_are_duplicate

logger = logging.getLogger(__name__)


def _excluded(scene: dict[str, Any]) -> bool:
    return bool(
        scene.get("material_status") == "excluded"
        or scene.get("interstitial")
        or scene.get("has_text")
        or scene.get("static")
    )


def _parse_response(body: dict[str, Any]) -> list[dict[str, Any]]:
    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
    text = str(content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    changes = parsed.get("changes") if isinstance(parsed, dict) else None
    if not isinstance(changes, list):
        raise ValueError("LLM response has no changes array")
    return [item for item in changes if isinstance(item, dict)]


def prepare_rerender(
    directory: Path,
    config: dict[str, Any],
    progress: Optional[Callable[[int, str], None]] = None,
) -> dict[str, Any]:
    from auto_amv.api.review import load_lyrics, load_raw_videos, load_review_marks, load_rhythm
    from auto_amv.pipeline.draft_edit import conflict, conflict_message, missing_dissolve_handles

    work = directory / "work"
    plan = read_json(work / "edit_decision.json", {}) or {}
    clips = [dict(clip) for clip in plan.get("clips") or []]
    if not clips:
        return plan
    raw = load_raw_videos(directory)
    videos = apply_scene_overrides(raw, edit.applied_materials(directory))
    catalog = edit.catalog_of(videos)
    cuts = read_json(work / "cut_segments.json", {}) or {}
    segments = cuts.get("applied_segments") or cuts.get("segments") or []
    by_id = {item.get("id"): item for item in segments}
    marks = {
        int(item.get("index") or 0): item
        for item in load_review_marks(directory, directory.name).get("clips") or []
    }

    def segment(index: int) -> dict[str, Any]:
        clip = clips[index]
        if clip.get("segment_id") in by_id:
            return by_id[clip["segment_id"]]
        return segments[index] if index < len(segments) else {}

    def locked(index: int) -> bool:
        return bool(
            marks.get(index, {}).get("locked")
            or clips[index].get("locked")
            or segment(index).get("locked")
        )

    required: set[int] = set()
    conflicts = []
    for index, clip in enumerate(clips):
        if "replace" not in (marks.get(index, {}).get("marks") or []):
            continue
        if locked(index):
            conflicts.append(
                conflict(index, clip, "已標記換鏡，但這段已鎖定，請先解鎖", segment(index).get("id"), True)
            )
        elif not clip.get("review_replacement_done"):
            required.add(index)
    if conflicts:
        raise edit.EditConflict(conflict_message(conflicts), conflicts, 409)

    runtime = config.get("runtime") or {}
    api_key = str(runtime.get("llm_api_key") or "")
    mode = str(runtime.get("llm_director") or "llm_mcp")
    use_llm = bool(api_key) and mode == "llm_mcp"
    if not required and not use_llm:
        return plan

    semantic = _semantic_index(config, videos, work)
    duplicate_penalty = _duplicate_penalty(config) if semantic is not None else 0.0
    duplicates = _NearDuplicates(semantic) if semantic is not None and duplicate_penalty else None
    stored_text = edit._StoredText(config)
    stored_lyrics = load_lyrics(directory) if semantic is not None else []

    protected: set[int] = set()
    for index, clip in enumerate(clips):
        seg = segment(index)
        mark = marks.get(index, {})
        if index in required:
            continue
        if (
            locked(index)
            or "keep" in (mark.get("marks") or [])
            or clip.get("manual_source")
            or clip.get("review_replacement_done")
            or seg.get("preferred_video_id") is not None
            or seg.get("preferred_scene_id") is not None
        ):
            protected.add(index)

    def compatible(index: int, candidate: dict[str, Any]) -> bool:
        key = edit.key_of(candidate)
        scene = catalog[key][1]
        original = clips[index]
        if index in required:
            old_key = edit.key_of(original)
            if key == old_key:
                return False
            old = catalog.get(old_key)
            if old and scenes_are_duplicate(scene, old[1], key[0], old_key[0], config):
                return False
        for other_index, other in enumerate(clips):
            if other_index == index:
                continue
            other_key = edit.key_of(other)
            entry = catalog.get(other_key)
            if key == other_key:
                part = edit.clip_part(candidate, scene)
                other_part = edit.clip_part(other, scene)
                if len(scene.get("material_parts") or []) > 1 and part is not None and other_part is not None and part != other_part:
                    continue
                return False
            if entry is None:
                continue
            other_scene = entry[1]
            if key[0] == other_key[0]:
                group = scene.get("scene_group")
                if group is not None and other_scene.get("scene_group") is not None and int(group) == int(other_scene["scene_group"]):
                    return False
                left = float(candidate["source_start"])
                right = left + float(candidate["source_duration"])
                other_left = float(other.get("source_start") or 0)
                other_right = other_left + float(other.get("source_duration") or 0)
                if min(right, other_right) - max(left, other_left) > 0.05:
                    return False
            if scenes_are_duplicate(scene, other_scene, key[0], other_key[0], config):
                return False
        return True

    def fit(index: int, key: tuple[str, int]) -> Optional[dict[str, Any]]:
        return place(index, key)[0]

    def place(index: int, key: tuple[str, int]) -> tuple[Optional[dict[str, Any]], bool]:
        entry = catalog.get(key)
        if entry is None or _excluded(entry[1]):
            return None, True
        video, scene = entry
        clip = clips[index]
        seg = segment(index)
        if not edit._preference_matches(seg, *key):
            # An explicit replacement overrides a preference for the rejected shot.
            if not (index in required and edit._preference_matches(seg, *edit.key_of(clip))):
                return None, True
        need = float(clip["timeline_end"]) - float(clip["timeline_start"])
        head, tail = handle_seconds(clips, index, config)
        attempts = [(head, tail)]
        if head or tail:
            attempts.append((min(head, 0.1), min(tail, 0.1)))
        fallback = None
        for h, t in attempts:
            for part in edit.material_ranges(scene):
                start, end = float(part["start_time"]), float(part["end_time"])
                fitted = edit._fit(start + h, end - t, need)
                if fitted is None:
                    continue
                fitted, clear = stored_text.place(scene, start + h, end - t, fitted)
                source, take, rate = fitted
                result = dict(clip)
                result.update(
                    {
                        "video_id": key[0],
                        "video_path": str(video.get("path") or ""),
                        "scene_id": key[1],
                        "source_start": source,
                        "source_duration": take,
                        "playback_rate": round(rate, 4),
                        "window_start": round(start, 3),
                        "window_end": round(end, 3),
                        "caption": str(scene.get("caption") or ""),
                        "vector": scene.get("vector"),
                    }
                )
                if compatible(index, result):
                    if clear:
                        return result, True
                    fallback = fallback or result
        return fallback, fallback is None

    def ranked(index: int, limit: int = 12) -> list[tuple[str, int]]:
        clip = clips[index]
        need = float(clip["timeline_end"]) - float(clip["timeline_start"])
        original = catalog.get(edit.key_of(clip))
        original_scene = original[1] if original else {}
        span_scores = None
        joins = []
        near: set[int] = set()
        if semantic is not None:
            span_scores = semantic.span_scores(
                stored_lyrics, float(clip["timeline_start"]), float(clip["timeline_end"])
            )
            for side in (index - 1, index + 1):
                if 0 <= side < len(clips):
                    other = semantic.row(*edit.key_of(clips[side]))
                    flag = _same_section(clips[side].get("section"), clip.get("section"))
                    if other is not None and flag is not None:
                        joins.append((other, flag))
            if duplicates is not None:
                # The clip being replaced counts too, so its look-alike is not offered first.
                for other_clip in clips:
                    other = semantic.row(*edit.key_of(other_clip))
                    if other is not None:
                        near.update(duplicates.near(other))
        scored = []
        for key, (_, scene) in catalog.items():
            if _excluded(scene) or key == edit.key_of(clip):
                continue
            longest = max((p["end_time"] - p["start_time"] for p in edit.material_ranges(scene)), default=0)
            if longest + 0.001 < need * SPEED_MIN:
                continue
            score = float(scene.get("visual_score") or 0.5)
            if longest >= need:
                score += 1.0
            if scene.get("material_status") == "preferred":
                score += 2.0
            if scene.get("mood") and scene.get("mood") == original_scene.get("mood"):
                score += 0.2
            if index in required and edit._preference_matches(segment(index), *key):
                seg = segment(index)
                if seg.get("preferred_video_id") is not None or seg.get("preferred_scene_id") is not None:
                    score += 10.0
            penalty = _small_text_penalty(scene, config)
            if penalty:
                score -= penalty
            row = semantic.row(*key) if semantic is not None else None
            if row is not None:
                score += semantic.lyric_bonus(span_scores, row)
                if joins:
                    score += sum(semantic.flow_bonus(other, row, flag) for other, flag in joins) / len(joins)
                if row in near:
                    score -= duplicate_penalty
            scored.append((score, key))
        scored.sort(key=lambda item: -item[0])
        result = []
        with_text = []
        for _, key in scored:
            fitted, clear = place(index, key)
            if fitted is not None:
                if not clear:
                    with_text.append(key)
                    continue
                result.append(key)
                if len(result) >= limit:
                    break
        return (result + with_text)[:limit] if with_text else result

    choices: dict[int, tuple[str, int]] = {}
    llm_used = False
    if use_llm:
        from auto_amv.pipeline.llm_client import chat_completion

        lyrics = load_lyrics(directory)
        editable = [index for index in range(len(clips)) if index not in protected]
        # Prioritize clips the user explicitly asked to replace.
        editable.sort(key=lambda index: (index not in required, index))
        for offset in range(0, len(editable), 30):
            check_cancelled()
            batch = editable[offset : offset + 30]
            if progress:
                progress(2 + int(8 * offset / max(1, len(editable))), "LLM 正在調整重新渲染的畫面")
            requests = []
            offered: dict[int, set[tuple[str, int]]] = {}
            for index in batch:
                candidates = ranked(index, 8)
                offered[index] = set(candidates)
                clip = clips[index]
                start, end = float(clip["timeline_start"]), float(clip["timeline_end"])
                lyric = " ".join(
                    str(line.get("text") or "")
                    for line in lyrics
                    if float(line.get("start") or 0) < end and float(line.get("end") or 0) > start
                )
                requests.append(
                    {
                        "index": index,
                        "start": start,
                        "end": end,
                        "section": clip.get("section") or "",
                        "lyric": lyric,
                        "comment": marks.get(index, {}).get("comment") or "",
                        "must_replace": index in required,
                        "current": {
                            "video_id": clip.get("video_id"),
                            "scene_id": clip.get("scene_id"),
                            "caption": clip.get("caption") or "",
                            **public_tags((catalog.get(edit.key_of(clip)) or ({}, {}))[1]),
                        },
                        "candidates": [
                            {
                                "video_id": key[0],
                                "scene_id": key[1],
                                "caption": str(catalog[key][1].get("caption") or "")[:160],
                                "mood": catalog[key][1].get("mood"),
                                "shot_scale": catalog[key][1].get("shot_scale"),
                                "duration": catalog[key][1].get("duration"),
                                **public_tags(catalog[key][1]),
                            }
                            for key in candidates
                        ],
                    }
                )
            prompt = (
                "You are an AMV editor reviewing an existing edit before rerendering. "
                "Choose footage that matches the music section and lyrics. "
                "Every clip with must_replace=true must receive a different candidate. "
                "For other clips, keep the current footage unless another candidate is clearly better. "
                "Do not assign the same candidate to multiple clips. "
                'Return only JSON: {"changes":[{"index":0,"video_id":"video_00","scene_id":1}]}.\n'
                + json.dumps({"clips": requests}, ensure_ascii=False)
            )
            try:
                body = chat_completion(
                    base_url=str(runtime.get("llm_base_url") or "https://api.openai.com/v1"),
                    api_key=api_key,
                    model=str(runtime.get("llm_model") or "gpt-4o-mini"),
                    messages=[
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    timeout=120.0,
                )
                for change in _parse_response(body):
                    try:
                        index = int(change["index"])
                        key = (str(change["video_id"]), int(change["scene_id"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if index in offered and key in offered[index]:
                        choices[index] = key
                llm_used = True
            except Exception as exc:
                # Do not log request details, which may contain credentials.
                logger.warning("LLM rerender failed, using rule-based selection (%s)", type(exc).__name__)
                break

    check_cancelled()
    changed = False
    order = sorted(required, key=lambda i: -(float(clips[i]["timeline_end"]) - float(clips[i]["timeline_start"])))
    order += sorted(index for index in choices if index not in required and index not in protected)

    for index in order:
        check_cancelled()
        selected = None
        if index in choices:
            selected = fit(index, choices[index])
        if selected is None and index in required:
            for key in ranked(index, 1):
                selected = fit(index, key)
        if selected is None:
            if index in required:
                conflicts.append(
                    conflict(
                        index,
                        clips[index],
                        "找不到可替換的不同畫面，請調整切點或增加素材",
                        segment(index).get("id"),
                    )
                )
            continue
        previous = clips[index]
        if index in required:
            selected["review_replacement_done"] = True
            selected.pop("manual_source", None)
        clips[index] = selected
        trial = {**plan, "clips": clips}
        before_missing = missing_dissolve_handles(
            {**plan, "clips": [previous if i == index else c for i, c in enumerate(clips)]},
            videos,
            config,
        )
        after_missing = missing_dissolve_handles(trial, videos, config)
        introduced = any(
            side not in before_missing.get(i, set())
            for i, sides in after_missing.items()
            for side in sides
        )
        if introduced:
            clips[index] = previous
            alternative = None
            if index in required:
                for key in ranked(index, 30):
                    candidate = fit(index, key)
                    if candidate is None:
                        continue
                    candidate["review_replacement_done"] = True
                    candidate.pop("manual_source", None)
                    clips[index] = candidate
                    remaining = missing_dissolve_handles({**plan, "clips": clips}, videos, config)
                    if not any(
                        side not in before_missing.get(i, set())
                        for i, sides in remaining.items()
                        for side in sides
                    ):
                        alternative = candidate
                        break
                    clips[index] = previous
            if alternative is None:
                if index in required:
                    conflicts.append(
                        conflict(
                            index,
                            clips[index],
                            "替換畫面無法保留現有轉場，請調整切點或更換轉場",
                            segment(index).get("id"),
                        )
                    )
                continue
        changed = True

    if conflicts:
        raise edit.EditConflict(conflict_message(conflicts, "換鏡失敗，已保留保存的修改"), conflicts, 409)
    if not changed and not llm_used:
        return plan

    result = deepcopy(plan)
    result["clips"] = clips
    result["director_source"] = "llm" if llm_used else plan.get("director_source") or "rules"
    rhythm = load_rhythm(directory)
    result = validate_edit(result, videos, float(rhythm.get("duration") or plan.get("audio_duration") or 0))
    with LOCK:
        write_json(work / "edit_decision.json", result)
    return result


def finish_rerender(directory: Path, job_id: str) -> None:
    """Clear replacement requests only after the new film has been rendered."""
    from auto_amv.api.review import load_review_marks

    work = directory / "work"
    with LOCK:
        plan = read_json(work / "edit_decision.json", {}) or {}
        clips = plan.get("clips") or []
        completed = {index for index, clip in enumerate(clips) if clip.get("review_replacement_done")}
        if not completed:
            return
        marks = load_review_marks(directory, job_id)
        remaining = []
        for mark in marks.get("clips") or []:
            item = dict(mark)
            if int(item.get("index") or 0) in completed:
                item["marks"] = [value for value in item.get("marks") or [] if value != "replace"]
            if item.get("marks") or item.get("comment") or item.get("locked"):
                remaining.append(item)
        marks["clips"] = remaining
        write_json(work / "review.json", marks)

        cuts = read_json(work / "cut_segments.json", {}) or {}
        cuts_changed = False
        for index in completed:
            clip = clips[index]
            clip.pop("review_replacement_done", None)
            for field in ("segments", "applied_segments"):
                for position, seg in enumerate(cuts.get(field) or []):
                    matches = seg.get("id") == clip.get("segment_id") if clip.get("segment_id") else position == index
                    if matches and (seg.get("preferred_video_id") is not None or seg.get("preferred_scene_id") is not None):
                        if not edit._preference_matches(seg, *edit.key_of(clip)):
                            seg["preferred_video_id"] = None
                            seg["preferred_scene_id"] = None
                            cuts_changed = True
        if cuts_changed:
            cuts["revision"] = int(cuts.get("revision") or 1) + 1
            write_json(work / "cut_segments.json", cuts)
        write_json(work / "edit_decision.json", plan)
