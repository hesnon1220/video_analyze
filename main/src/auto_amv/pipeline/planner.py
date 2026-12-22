from __future__ import annotations

from typing import Any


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

    cuts = [0.0]
    if beat_times:
        for index, beat in enumerate(beat_times):
            if index % beats_per_cut != 0:
                continue
            if beat - cuts[-1] >= min_clip:
                cuts.append(beat)
    else:
        cursor = min_clip
        while cursor < duration - min_clip:
            cuts.append(cursor)
            cursor += min(max_clip, 2.0)

    if duration - cuts[-1] < min_clip and len(cuts) > 1:
        cuts.pop()
    cuts.append(duration)

    segments: list[dict[str, float]] = []
    for start, end in zip(cuts, cuts[1:]):
        cursor = start
        while end - cursor > max_clip + 0.05:
            segments.append({"start": round(cursor, 3), "end": round(cursor + max_clip, 3)})
            cursor += max_clip
        if end - cursor >= 0.2:
            segments.append({"start": round(cursor, 3), "end": round(end, 3)})
    if not segments:
        segments.append({"start": 0.0, "end": round(duration, 3)})
    return segments


def plan_edit(
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    segments = build_beat_segments(rhythm, config)
    pool: list[dict[str, Any]] = []
    for video in videos:
        video_duration = float((video.get("info") or {}).get("duration") or 0.0)
        scenes = video.get("scenes") or []
        if not video_duration and scenes:
            video_duration = float(scenes[-1]["end_time"])
        for scene in scenes:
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
                }
            )
    if not pool:
        raise ValueError("no scenes available for editing")

    reuse_penalty = float(config.get("editing", {}).get("reuse_penalty", 0.35))
    visual_weight = float(config.get("editing", {}).get("visual_weight", 0.45))
    usage: dict[tuple[str, int], int] = {}
    clips: list[dict[str, Any]] = []

    for index, segment in enumerate(segments):
        need = max(0.2, float(segment["end"]) - float(segment["start"]))
        best = None
        best_score = float("-inf")
        for candidate in pool:
            key = (candidate["video_id"], int(candidate["scene_id"]))
            used = usage.get(key, 0)
            length_score = min(candidate["scene_duration"] / need, 1.5)
            score = (
                length_score * (1.0 - visual_weight)
                + candidate["visual_score"] * visual_weight
                - used * reuse_penalty
            )
            # Rotate through the pool so consecutive clips are less repetitive.
            score -= 0.01 * ((index + int(candidate["scene_id"])) % max(len(pool), 1))
            if clips and candidate["video_id"] == clips[-1]["video_id"] and len({item["video_id"] for item in pool}) > 1:
                score -= 0.08
            if score > best_score:
                best_score = score
                best = candidate
        assert best is not None
        key = (best["video_id"], int(best["scene_id"]))
        usage[key] = usage.get(key, 0) + 1

        video_duration = max(best["video_duration"], best["scene_end"])
        source_start = best["scene_start"]
        if best["scene_duration"] > need:
            offset = (best["scene_duration"] - need) / 2
            source_start = best["scene_start"] + offset
        if source_start + need > video_duration:
            source_start = max(0.0, video_duration - need)
        source_duration = min(need, max(0.2, video_duration - source_start))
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
            }
        )

    return {
        "audio_duration": float(rhythm["duration"]),
        "bpm": rhythm.get("bpm"),
        "clip_count": len(clips),
        "clips": clips,
    }
