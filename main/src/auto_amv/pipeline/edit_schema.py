from __future__ import annotations

from typing import Any, Optional

from auto_amv.pipeline.overrides import SPEED_MAX, SPEED_MIN
from auto_amv.pipeline.similarity import scenes_are_duplicate

ALLOWED_TRANSITIONS = {"cut", "fade", "flash", "dissolve"}
CLIP_REQUIRED = (
    "index",
    "timeline_start",
    "timeline_end",
    "video_id",
    "scene_id",
    "source_start",
    "source_duration",
)


class EditSchemaError(ValueError):
    def __init__(self, message: str, index: Optional[int] = None):
        super().__init__(message)
        self.index = index


def validate_edit(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    duration: Optional[float] = None,
) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise EditSchemaError("edit plan must be an object")
    clips = plan.get("clips")
    if not isinstance(clips, list) or not clips:
        raise EditSchemaError("edit plan must contain clips")

    catalog = _scene_catalog(videos)
    cleaned = []
    used_scenes: set[tuple[str, int]] = set()
    used_parts: dict[tuple[str, int], set[int]] = {}
    used_groups: set[tuple[str, int]] = set()
    used_visuals: list[tuple[str, dict[str, Any]]] = []
    for index, raw in enumerate(clips):
        try:
            if not isinstance(raw, dict):
                raise EditSchemaError("clip must be an object")
            clip = dict(raw)
            clip.setdefault("index", index)
            missing = [key for key in CLIP_REQUIRED if clip.get(key) is None]
            if missing:
                raise EditSchemaError(f"clip missing fields: {', '.join(missing)}")

            video_id = str(clip["video_id"])
            scene_id = int(clip["scene_id"])
            scene = catalog.get((video_id, scene_id))
            if scene is None:
                raise EditSchemaError("clip refers to an unknown scene")
            scene_key = (video_id, scene_id)
            if scene.get("material_status") == "excluded":
                raise EditSchemaError("片段使用了已排除的素材，請重新編排")
            split_part = None
            parts = scene.get("material_parts") or []
            if len(parts) == 1 and scene.get("detected_parts"):
                try:
                    clip_start = float(raw.get("source_start"))
                    clip_end = clip_start + float(raw.get("source_duration"))
                except (TypeError, ValueError) as exc:
                    raise EditSchemaError("clip duration is invalid") from exc
                if (
                    clip_start < float(parts[0]["start_time"]) - 0.002
                    or clip_end > float(parts[0]["end_time"]) + 0.002
                ):
                    raise EditSchemaError("clip source is outside the selected scene")
            if len(parts) > 1:
                try:
                    clip_start = float(raw.get("source_start"))
                    clip_end = clip_start + float(raw.get("source_duration"))
                except (TypeError, ValueError) as exc:
                    raise EditSchemaError("clip duration is invalid") from exc
                for part_index, part in enumerate(parts):
                    if (
                        clip_start >= float(part["start_time"]) - 0.002
                        and clip_end <= float(part["end_time"]) + 0.002
                    ):
                        split_part = part_index
                        break
                if split_part is None:
                    raise EditSchemaError("clip source is outside the selected scene")
                if split_part in used_parts.get(scene_key, set()):
                    raise EditSchemaError("clip reuses a previously selected scene")
                used_parts.setdefault(scene_key, set()).add(split_part)
            same_split = scene_key in used_scenes and split_part is not None
            if scene_key in used_scenes and not same_split:
                raise EditSchemaError("clip reuses a previously selected scene")
            if scene.get("interstitial"):
                raise EditSchemaError("clip uses an interstitial scene")
            if scene.get("has_text"):
                raise EditSchemaError("clip uses a scene with on-screen text")
            if scene.get("static"):
                raise EditSchemaError("clip uses a static scene")
            if scene.get("scene_group") is not None and not same_split:
                group_key = (video_id, int(scene["scene_group"]))
                if group_key in used_groups:
                    raise EditSchemaError("clip reuses a continuous scene")
                used_groups.add(group_key)
            for used_video_id, used_scene in used_visuals:
                if split_part is not None and used_video_id == video_id and used_scene.get("id") == scene.get("id"):
                    continue
                if scenes_are_duplicate(scene, used_scene, video_id, used_video_id):
                    raise EditSchemaError("clip repeats a previously selected shot")
            used_scenes.add(scene_key)
            used_visuals.append((video_id, scene))

            expected_path = str(scene["video_path"])
            given_path = str(clip.get("video_path") or expected_path)
            if given_path != expected_path:
                raise EditSchemaError("clip path is outside the analyzed videos")

            timeline_start = float(clip["timeline_start"])
            timeline_end = float(clip["timeline_end"])
            source_start = float(clip["source_start"])
            source_duration = float(clip["source_duration"])
            if timeline_end <= timeline_start:
                raise EditSchemaError("clip timeline is invalid")
            if source_duration <= 0:
                raise EditSchemaError("clip duration is invalid")
            if duration is not None and (timeline_start < -0.05 or timeline_end > float(duration) + 0.05):
                raise EditSchemaError("clip timeline exceeds audio duration")

            scene_start = float(scene["start_time"])
            scene_end = float(scene["end_time"])
            if source_start < scene_start - 0.05 or source_start + source_duration > scene_end + 0.05:
                raise EditSchemaError("clip source is outside the selected scene")

            # Transition handles must stay inside the same detected scene.
            bound_start, bound_end = scene_start, scene_end
            if parts:
                for part in parts:
                    left, right = float(part["start_time"]), float(part["end_time"])
                    if source_start >= left - 0.002 and source_start + source_duration <= right + 0.002:
                        bound_start, bound_end = max(scene_start, left), min(scene_end, right)
                        break
            existing_start = clip.get("window_start")
            existing_end = clip.get("window_end")
            clip["window_start"] = round(
                max(float(existing_start or 0.0), bound_start), 3
            )
            clip["window_end"] = round(
                min(float(existing_end), bound_end) if existing_end else bound_end, 3
            )

            transition = str(clip.get("transition") or "cut").strip().lower()
            if transition not in ALLOWED_TRANSITIONS:
                raise EditSchemaError("unsupported transition")

            playback_rate = float(clip.get("playback_rate") or 1.0)
            if playback_rate < SPEED_MIN - 0.001 or playback_rate > SPEED_MAX + 0.001:
                raise EditSchemaError("playback rate is outside the allowed range")

            cleaned.append(
                {
                    **clip,
                    "index": int(clip["index"]),
                    "timeline_start": round(timeline_start, 3),
                    "timeline_end": round(timeline_end, 3),
                    "video_id": video_id,
                    "video_path": expected_path,
                    "scene_id": scene_id,
                    "source_start": round(max(source_start, 0.0), 3),
                    "source_duration": round(source_duration, 3),
                    "playback_rate": round(playback_rate, 4),
                    "transition": transition,
                    "section": str(clip.get("section") or ""),
                    "caption": str(clip.get("caption") or ""),
                    "lyric": str(clip.get("lyric") or ""),
                    "window_start": clip.get("window_start"),
                    "window_end": clip.get("window_end"),
                    "vector": clip.get("vector"),
                }
            )
        except EditSchemaError as exc:
            exc.index = index
            raise

    validated = dict(plan)
    validated["clips"] = cleaned
    validated["clip_count"] = len(cleaned)
    return validated


def public_plan(plan: dict[str, Any]) -> dict[str, Any]:
    clips = []
    for clip in plan.get("clips") or []:
        clips.append(
            {
                "index": clip.get("index"),
                "timeline_start": clip.get("timeline_start"),
                "timeline_end": clip.get("timeline_end"),
                "video_id": clip.get("video_id"),
                "scene_id": clip.get("scene_id"),
                "source_start": clip.get("source_start"),
                "source_duration": clip.get("source_duration"),
                "playback_rate": clip.get("playback_rate") or 1.0,
                "transition": clip.get("transition") or "cut",
                "section": clip.get("section") or "",
                "caption": clip.get("caption") or "",
                "lyric": clip.get("lyric") or "",
                **({"segment_id": clip["segment_id"]} if clip.get("segment_id") else {}),
            }
        )
    return {
        "audio_duration": plan.get("audio_duration"),
        "bpm": plan.get("bpm"),
        "clip_count": len(clips),
        "director_source": plan.get("director_source") or "rules",
        "clips": clips,
    }


def _scene_catalog(videos: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    catalog: dict[tuple[str, int], dict[str, Any]] = {}
    for video in videos:
        video_id = str(video.get("id") or "")
        video_path = str(video.get("path") or "")
        video_duration = float((video.get("info") or {}).get("duration") or 0.0)
        for scene in video.get("scenes") or []:
            catalog[(video_id, int(scene["id"]))] = {
                "id": int(scene["id"]),
                "video_path": video_path,
                "video_duration": video_duration or float(scene.get("end_time") or 0.0),
                "start_time": float(scene["start_time"]),
                "end_time": float(scene["end_time"]),
                "caption": str(scene.get("caption") or ""),
                "signature": scene.get("signature"),
                "interstitial": bool(scene.get("interstitial")),
                "has_text": bool(scene.get("has_text")),
                "static": bool(scene.get("static")),
                "scene_group": scene.get("scene_group"),
                **(
                    {"material_status": scene["material_status"]}
                    if "material_status" in scene
                    else {}
                ),
                **(
                    {"material_parts": scene["material_parts"]}
                    if scene.get("material_parts")
                    else {}
                ),
            }
    return catalog
