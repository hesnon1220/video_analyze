from __future__ import annotations

import json
import logging
from typing import Any, Optional

import httpx

from auto_amv.pipeline.edit_schema import EditSchemaError, public_plan, validate_edit
from auto_amv.pipeline.planner import plan_edit

logger = logging.getLogger(__name__)


def direct_edit(
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    config: dict[str, Any],
    lyrics: Optional[list[dict[str, Any]]] = None,
    rule_plan: Optional[dict[str, Any]] = None,
    allow_llm: bool = True,
) -> dict[str, Any]:
    plan = rule_plan or plan_edit(videos, rhythm, config, lyrics=lyrics)
    plan = _with_default_transitions(plan)
    runtime = config.get("runtime") or {}
    api_key = str(runtime.get("llm_api_key") or "")
    mode = str(runtime.get("llm_director") or "llm_mcp")
    if not allow_llm or not api_key or mode != "llm_mcp":
        plan["director_source"] = "rules"
        return validate_edit(plan, videos, float(rhythm.get("duration") or 0.0))

    try:
        from auto_amv.pipeline.llm_agent import run_cut_agent

        return run_cut_agent(
            videos=videos,
            rhythm=rhythm,
            lyrics=lyrics or [],
            config=config,
            audio_path=str(runtime.get("audio_path") or "") or None,
        )
    except Exception as exc:
        logger.warning("LLM director failed, fallback to rules: %s", exc)
        plan["director_source"] = "rules"
        return validate_edit(plan, videos, float(rhythm.get("duration") or 0.0))


def _with_default_transitions(plan: dict[str, Any]) -> dict[str, Any]:
    clips = []
    for clip in plan.get("clips") or []:
        item = dict(clip)
        item.setdefault("transition", "cut")
        clips.append(item)
    updated = dict(plan)
    updated["clips"] = clips
    return updated


def _llm_plan(
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    lyrics: list[dict[str, Any]],
    rule_plan: dict[str, Any],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "rhythm": {
            "duration": rhythm.get("duration"),
            "bpm": rhythm.get("bpm"),
            "sections": rhythm.get("sections") or [],
        },
        "lyrics": [
            {"start": item.get("start"), "end": item.get("end"), "text": item.get("text")}
            for item in lyrics
        ],
        "scenes": _public_scenes(videos),
        "rule_plan": public_plan(rule_plan),
    }
    prompt = (
        "You are an AMV editor. Read only the JSON analysis. "
        "Return JSON with a clips array. Each clip may set video_id, scene_id, "
        "timeline_start, timeline_end, source_start, source_duration, transition. "
        "transition must be one of cut, fade, flash, dissolve. "
        "Do not include file paths, ffmpeg filters, or host commands.\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    base_url = str(runtime.get("llm_base_url") or "https://api.openai.com/v1").rstrip("/")
    model = str(runtime.get("llm_model") or "gpt-4o-mini")
    response = httpx.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {runtime.get('llm_api_key')}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=20.0,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise EditSchemaError("LLM output must be an object")
    return parsed


def _resolve_llm_plan(
    proposed: dict[str, Any],
    videos: list[dict[str, Any]],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    clips = proposed.get("clips")
    if not isinstance(clips, list) or not clips:
        raise EditSchemaError("LLM plan has no clips")
    catalog = {}
    for video in videos:
        for scene in video.get("scenes") or []:
            catalog[(str(video["id"]), int(scene["id"]))] = (video, scene)

    resolved = []
    for index, raw in enumerate(clips):
        if not isinstance(raw, dict):
            raise EditSchemaError("LLM clip must be an object")
        if raw.get("video_path") or raw.get("path") or raw.get("filter"):
            raise EditSchemaError("LLM clip cannot include paths or filters")
        video_id = str(raw.get("video_id") or "")
        scene_id = int(raw.get("scene_id"))
        found = catalog.get((video_id, scene_id))
        if found is None:
            raise EditSchemaError("LLM clip refers to an unknown scene")
        video, scene = found
        timeline_start = float(raw.get("timeline_start"))
        timeline_end = float(raw.get("timeline_end"))
        need = max(0.2, timeline_end - timeline_start)
        source_start = float(raw.get("source_start") if raw.get("source_start") is not None else scene["start_time"])
        source_duration = float(raw.get("source_duration") if raw.get("source_duration") is not None else need)
        resolved.append(
            {
                "index": index,
                "timeline_start": timeline_start,
                "timeline_end": timeline_end,
                "video_id": video_id,
                "video_path": video["path"],
                "scene_id": scene_id,
                "source_start": source_start,
                "source_duration": source_duration,
                "transition": str(raw.get("transition") or "cut"),
                "section": str(raw.get("section") or ""),
                "caption": str(scene.get("caption") or ""),
                "lyric": str(raw.get("lyric") or ""),
            }
        )
    return {
        "audio_duration": fallback.get("audio_duration"),
        "bpm": fallback.get("bpm"),
        "clip_count": len(resolved),
        "clips": resolved,
    }


def _public_scenes(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scenes = []
    for video in videos:
        for scene in video.get("scenes") or []:
            scenes.append(
                {
                    "video_id": video.get("id"),
                    "id": scene.get("id"),
                    "start_time": scene.get("start_time"),
                    "end_time": scene.get("end_time"),
                    "duration": scene.get("duration"),
                    "visual_score": scene.get("visual_score"),
                    "character_score": scene.get("character_score"),
                    "motion": scene.get("motion"),
                    "shot_scale": scene.get("shot_scale"),
                    "mood": scene.get("mood"),
                    "caption": scene.get("caption"),
                    **public_tags(scene),
                }
            )
    return scenes


def public_tags(scene: dict[str, Any]) -> dict[str, list[str]]:
    """Scene tags for an LLM prompt, or nothing when the scene has none."""
    tags = scene.get("tags")
    if not isinstance(tags, (list, tuple)):
        return {}
    cleaned = [tag.strip()[:40] for tag in tags if isinstance(tag, str) and tag.strip()][:20]
    return {"tags": cleaned} if cleaned else {}
