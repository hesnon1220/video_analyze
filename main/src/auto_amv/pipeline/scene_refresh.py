"""Check cached scenes from older detection versions before rerendering."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.project_io import LOCK, read_json, write_json
from auto_amv.pipeline import scene_detector as detector

logger = logging.getLogger(__name__)


def _split(start: float, end: float, transitions: list[dict[str, Any]], trim: float) -> list[dict[str, float]]:
    parts: list[dict[str, float]] = []
    cursor = start
    for item in transitions:
        time = float(item["time"])
        if time <= start + 0.02 or time >= end - 0.02:
            continue
        before = min(time, float(item["begin"])) if item.get("gradual") else time
        left_end = min(before, time - trim)
        if left_end - cursor >= 0.4:
            parts.append({"start_time": round(cursor, 3), "end_time": round(left_end, 3)})
        cursor = max(cursor, float(item["end"]) if item.get("gradual") else time)
    if end - cursor >= 0.4:
        parts.append({"start_time": round(cursor, 3), "end_time": round(end, 3)})
    return parts


def refresh_used_scenes(
    directory: Path,
    config: dict[str, Any],
    progress: Optional[Callable[[int, str], None]] = None,
) -> bool:
    """Analyze only unchecked scenes used by the current plan, preserving scene IDs."""
    from auto_amv.pipeline import project_edit as edit

    work = directory / "work"
    videos = read_json(work / "scenes.json", []) or []
    plan = read_json(work / "edit_decision.json", {}) or {}
    clips = plan.get("clips") or []
    if not videos or not clips:
        return False
    catalog = edit.catalog_of(videos)
    video_info = {str(video.get("id")): video for video in videos}
    pending = []
    seen = set()
    for clip in clips:
        key = edit.key_of(clip)
        if key in seen or key not in catalog:
            continue
        seen.add(key)
        _, scene = catalog[key]
        if int(scene.get("detection_version") or 1) < detector.SCENE_DETECTION_VERSION:
            pending.append(key)
    if not pending:
        return False

    settings = config.get("scene_detection") or {}
    trim = max(0.0, float(settings.get("tail_trim_sec", 0.5)))
    results: dict[tuple[str, int], list[dict[str, float]]] = {}
    for count, key in enumerate(pending):
        check_cancelled()
        if progress and count % 10 == 0:
            progress(1, f"檢查已使用鏡頭內的畫面切換 {count + 1}/{len(pending)}")
        video, scene = catalog[key]
        path = Path(str(video.get("path") or ""))
        if not path.is_file():
            continue
        fps = float((video_info[key[0]].get("info") or {}).get("fps") or 24.0)
        start, end = float(scene["start_time"]), float(scene["end_time"])
        try:
            # Avoid reading into the following shot.
            samples = detector._read_samples(path, config, start, max(start, end - 1.0 / fps), fps)
            samples = [sample for sample in samples if start - 0.001 <= sample.time < end]
            transitions = detector._analyze_samples(samples, config) if samples else []
            hard = [item for item in transitions if not item["gradual"]]
            refined = detector._refine_color_cuts(
                path,
                hard,
                fps,
                float(settings.get("sample_fps", 6)),
                int(settings.get("resize_width", 160)),
            )
            for item in hard:
                item["time"] = refined.get(float(item["time"]), item["time"])
            transitions.sort(key=lambda item: float(item["time"]))
            internal = [item for item in transitions if start + 0.02 < float(item["time"]) < end - 0.02]
            results[key] = _split(start, end, internal, trim) if internal else []
        except (OSError, ValueError) as exc:
            logger.warning("Unable to recheck cached scene %s/%s: %s", key[0], key[1], type(exc).__name__)

    if not results:
        return False

    changed = False
    with LOCK:
        # Reload so concurrent metadata changes are preserved.
        videos = read_json(work / "scenes.json", []) or []
        current = edit.catalog_of(videos)
        for key, parts in results.items():
            if key not in current:
                continue
            scene = current[key][1]
            scene["detection_version"] = detector.SCENE_DETECTION_VERSION
            if parts:
                scene["detected_parts"] = parts
                changed = True
        write_json(work / "scenes.json", videos)

        if changed:
            from auto_amv.pipeline.overrides import apply_scene_overrides

            effective = edit.catalog_of(apply_scene_overrides(videos, edit.applied_materials(directory)))
            plan = read_json(work / "edit_decision.json", {}) or {}
            for clip in plan.get("clips") or []:
                key = edit.key_of(clip)
                if not results.get(key) or key not in effective:
                    continue
                scene = effective[key][1]
                part_index = edit.clip_part(clip, scene)
                if part_index is not None:
                    part = edit.material_ranges(scene)[part_index]
                    clip["window_start"] = float(part["start_time"])
                    clip["window_end"] = float(part["end_time"])
            plan["draft_pending"] = True
            write_json(work / "edit_decision.json", plan)
    return changed
