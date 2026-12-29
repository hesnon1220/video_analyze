from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from auto_amv.pipeline.captions import describe_scenes
from auto_amv.pipeline.composer import render_edit
from auto_amv.pipeline.director import direct_edit
from auto_amv.pipeline.edit_schema import ALLOWED_TRANSITIONS, EditSchemaError, validate_edit
from auto_amv.pipeline.features import score_scenes
from auto_amv.pipeline.fit_score import public_fit_score, score_edit
from auto_amv.pipeline.lyrics import parse_lyrics
from auto_amv.pipeline.oped import clip_scenes_to_window, detect_content_windows
from auto_amv.pipeline.refine import (
    adjust_edit,
    drop_spikes,
    locked_from_config,
    refine_edit,
    replace_clip,
    resize_clip,
)
from auto_amv.pipeline.rhythm import analyze_rhythm
from auto_amv.pipeline.scene_detector import detect_scenes
from auto_amv.pipeline.similarity import assign_scene_groups, drop_interstitial_scenes
from auto_amv.pipeline.timeline_qa import inspect_timeline, public_timeline_qa
from auto_amv.pipeline.vectors import attach_scene_vectors

ToolFn = Callable[..., Any]


def list_tools() -> list[str]:
    return [
        "analyze_music",
        "analyze_video",
        "propose_edit",
        "validate_edit",
        "score_edit",
        "adjust_edit",
        "refine_edit",
        "replace_clip",
        "resize_clip",
        "drop_spikes",
        "set_transition",
        "burn_subtitles",
        "render",
        "inspect_timeline",
        *SUBTITLE_TOOL_NAMES,
    ]


SUBTITLE_TOOL_NAMES = (
    "get_subtitle_context",
    "identify_song",
    "search_lyrics",
    "fetch_lyrics",
    "separate_vocals",
    "transcribe_vocals",
    "align_lyrics",
    "annotate_lyrics",
    "build_subtitles",
    "review_subtitles",
)


def call_tool(name: str, payload: dict[str, Any]) -> Any:
    tools = _tools()
    if name not in tools:
        raise EditSchemaError("unknown tool")
    return tools[name](payload)


def _tools() -> dict[str, ToolFn]:
    tools: dict[str, ToolFn] = {
        "analyze_music": _analyze_music,
        "analyze_video": _analyze_video,
        "propose_edit": _propose_edit,
        "validate_edit": _validate_edit,
        "score_edit": _score_edit,
        "adjust_edit": _adjust_edit,
        "refine_edit": _refine_edit,
        "replace_clip": _replace_clip,
        "resize_clip": _resize_clip,
        "drop_spikes": _drop_spikes,
        "set_transition": _set_transition,
        "burn_subtitles": _burn_subtitles,
        "render": _render,
        "inspect_timeline": _inspect_timeline,
    }
    from functools import partial

    for name in SUBTITLE_TOOL_NAMES:
        tools[name] = partial(_subtitle_tool, name)
    return tools


def _subtitle_tool(name: str, payload: dict[str, Any]) -> Any:
    from auto_amv.pipeline.auto_lyrics_tools import call_subtitle_tool

    return call_subtitle_tool(name, payload)


def tool_descriptions() -> dict[str, str]:
    """Describe subtitle tools for clients that expose the tool registry."""
    from auto_amv.pipeline.auto_lyrics import subtitle_tool_specs

    descriptions = {
        spec["function"]["name"]: spec["function"]["description"]
        for spec in subtitle_tool_specs()
    }
    descriptions["burn_subtitles"] = "Parse a subtitle file and return its lyrics; this legacy tool does not burn subtitles into video."
    return descriptions


def _analyze_music(payload: dict[str, Any]) -> dict[str, Any]:
    audio_path = _job_file(payload, "audio_path")
    return analyze_rhythm(audio_path, payload.get("config") or {})


def _analyze_video(payload: dict[str, Any]) -> list[dict[str, Any]]:
    video_path = _job_file(payload, "video_path")
    config = payload.get("config") or {}
    window = detect_content_windows([video_path], config)[0]
    scenes = detect_scenes(
        video_path,
        config,
        start_time=float(window["start"]),
        end_time=float(window["end"]),
    )
    scenes = clip_scenes_to_window(scenes, float(window["start"]), float(window["end"]))
    scenes = score_scenes(video_path, scenes, config)
    scenes = drop_interstitial_scenes(scenes)
    scenes = describe_scenes(video_path, scenes)
    threshold = float((config.get("editing") or {}).get("static_motion", 0.025))
    for scene in scenes:
        if "motion" in scene:
            scene["static"] = float(scene.get("motion") or 0.0) < threshold
    scenes = assign_scene_groups(scenes, config)
    scenes = attach_scene_vectors(scenes, 0, 1, window)
    return scenes


def _propose_edit(payload: dict[str, Any]) -> dict[str, Any]:
    return direct_edit(
        videos=payload.get("videos") or [],
        rhythm=payload.get("rhythm") or {},
        config=payload.get("config") or {},
        lyrics=payload.get("lyrics") or [],
        allow_llm=False,
    )


def _validate_edit(payload: dict[str, Any]) -> dict[str, Any]:
    return validate_edit(
        payload.get("plan") or {},
        payload.get("videos") or [],
        payload.get("duration"),
    )


def _assert_unlocked(payload: dict[str, Any], index: int, include_next: bool = False) -> None:
    locked = locked_from_config(payload.get("config") or {})
    if index in locked:
        raise EditSchemaError("clip is locked")
    if include_next and (index + 1) in locked:
        raise EditSchemaError("next clip is locked")


def _set_transition(payload: dict[str, Any]) -> dict[str, Any]:
    plan = dict(payload.get("plan") or {})
    clips = [dict(item) for item in plan.get("clips") or []]
    index = int(payload.get("index"))
    transition = str(payload.get("transition") or "cut").strip().lower()
    if transition not in ALLOWED_TRANSITIONS:
        raise EditSchemaError("unsupported transition")
    if index < 0 or index >= len(clips):
        raise EditSchemaError("clip index out of range")
    _assert_unlocked(payload, index)
    clips[index]["transition"] = transition
    plan["clips"] = clips
    return validate_edit(plan, payload.get("videos") or [], payload.get("duration"))


def _burn_subtitles(payload: dict[str, Any]) -> dict[str, Any]:
    """Legacy compatibility tool: parse lyrics only. Use build_subtitles for generated drafts."""
    lyrics_path = _job_file(payload, "lyrics_path")
    duration = float(payload.get("duration") or 0.0)
    lines = parse_lyrics(lyrics_path, duration, alignment=payload.get("alignment"))
    return {"lyrics": lines, "count": len(lines)}


def _render(payload: dict[str, Any]) -> dict[str, Any]:
    plan = validate_edit(
        payload.get("plan") or {},
        payload.get("videos") or [],
        payload.get("duration"),
    )
    output = render_edit(
        plan=plan,
        audio_path=_job_file(payload, "audio_path"),
        work_dir=_job_dir(payload, "work_dir"),
        output_path=_job_file(payload, "output_path", must_exist=False),
        config=payload.get("config") or {},
        allowed_roots=[_job_dir(payload, "job_dir")],
        lyrics=payload.get("lyrics"),
    )
    return {"output": output.name}


def _optional_audio(payload: dict[str, Any]):
    if not payload.get("audio_path"):
        return None
    return _job_file(payload, "audio_path")


def _score_edit(payload: dict[str, Any]) -> dict[str, Any]:
    return public_fit_score(
        score_edit(
            payload.get("plan") or {},
            payload.get("videos") or [],
            payload.get("rhythm") or {},
            audio_path=_optional_audio(payload),
            config=payload.get("config") or {},
        )
    )


def _adjust_edit(payload: dict[str, Any]) -> dict[str, Any]:
    plan, actions = adjust_edit(
        payload.get("plan") or {},
        payload.get("videos") or [],
        payload.get("rhythm") or {},
        score=payload.get("score"),
        config=payload.get("config") or {},
        audio_path=_optional_audio(payload),
    )
    validated = validate_edit(plan, payload.get("videos") or [], payload.get("duration"))
    return {"plan": validated, "actions": actions}


def _refine_edit(payload: dict[str, Any]) -> dict[str, Any]:
    result = refine_edit(
        payload.get("plan") or {},
        payload.get("videos") or [],
        payload.get("rhythm") or {},
        config=payload.get("config") or {},
        audio_path=_optional_audio(payload),
    )
    return {"plan": result["plan"], "score": result["score"]}


def _replace_clip(payload: dict[str, Any]) -> dict[str, Any]:
    _assert_unlocked(payload, int(payload.get("index")))
    plan = replace_clip(
        payload.get("plan") or {},
        payload.get("videos") or [],
        int(payload.get("index")),
        str(payload.get("video_id") or ""),
        int(payload.get("scene_id")),
    )
    return validate_edit(plan, payload.get("videos") or [], payload.get("duration"))


def _resize_clip(payload: dict[str, Any]) -> dict[str, Any]:
    _assert_unlocked(payload, int(payload.get("index")), include_next=True)
    plan = resize_clip(
        payload.get("plan") or {},
        payload.get("rhythm") or {},
        int(payload.get("index")),
        float(payload.get("timeline_end")),
    )
    return validate_edit(plan, payload.get("videos") or [], payload.get("duration"))


def _drop_spikes(payload: dict[str, Any]) -> dict[str, Any]:
    plan, actions = drop_spikes(
        payload.get("plan") or {},
        payload.get("videos") or [],
        score=payload.get("score"),
        config=payload.get("config") or {},
    )
    if payload.get("score") is None:
        scored = score_edit(
            payload.get("plan") or {},
            payload.get("videos") or [],
            payload.get("rhythm") or {},
            audio_path=_optional_audio(payload),
            config=payload.get("config") or {},
        )
        plan, actions = drop_spikes(
            payload.get("plan") or {},
            payload.get("videos") or [],
            score=scored,
            config=payload.get("config") or {},
        )
    validated = validate_edit(plan, payload.get("videos") or [], payload.get("duration"))
    return {"plan": validated, "actions": actions}


def _inspect_timeline(payload: dict[str, Any]) -> dict[str, Any]:
    video_path = _job_file(payload, "video_path")
    audio_raw = payload.get("audio_path")
    audio_path = _job_file(payload, "audio_path") if audio_raw else None
    work_dir = _job_dir(payload, "work_dir")
    plan = payload.get("plan")
    rhythm = payload.get("rhythm")
    if plan is None and (work_dir / "edit_decision.json").exists():
        import json

        plan = json.loads((work_dir / "edit_decision.json").read_text(encoding="utf-8"))
    if rhythm is None and (work_dir / "rhythm.json").exists():
        import json

        rhythm = json.loads((work_dir / "rhythm.json").read_text(encoding="utf-8"))
    report = inspect_timeline(
        video_path,
        work_dir / "timeline_qa",
        audio_path=audio_path,
        plan=plan,
        rhythm=rhythm,
        config=payload.get("config") or {},
    )
    return public_timeline_qa(report)


def _job_dir(payload: dict[str, Any], key: str) -> Path:
    root = Path(payload.get("job_dir") or "").resolve()
    path = Path(payload.get(key) or root).resolve()
    if not root.exists():
        raise EditSchemaError("job directory is missing")
    if root not in path.parents and path != root:
        raise EditSchemaError("path is outside the job directory")
    return path


def _job_file(payload: dict[str, Any], key: str, must_exist: bool = True) -> Path:
    path = Path(payload.get(key) or "").resolve()
    root = Path(payload.get("job_dir") or "").resolve()
    if not root.exists():
        raise EditSchemaError("job directory is missing")
    if root not in path.parents and path != root:
        raise EditSchemaError("path is outside the job directory")
    if must_exist and not path.exists():
        raise EditSchemaError("required file is missing")
    return path
