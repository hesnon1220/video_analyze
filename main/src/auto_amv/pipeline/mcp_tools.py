from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from auto_amv.pipeline.captions import describe_scenes
from auto_amv.pipeline.composer import render_edit
from auto_amv.pipeline.director import direct_edit
from auto_amv.pipeline.edit_schema import ALLOWED_TRANSITIONS, EditSchemaError, validate_edit
from auto_amv.pipeline.features import score_scenes
from auto_amv.pipeline.lyrics import parse_lyrics
from auto_amv.pipeline.oped import clip_scenes_to_window, detect_content_windows
from auto_amv.pipeline.rhythm import analyze_rhythm
from auto_amv.pipeline.scene_detector import detect_scenes
from auto_amv.pipeline.similarity import assign_scene_groups, drop_interstitial_scenes
from auto_amv.pipeline.vectors import attach_scene_vectors

ToolFn = Callable[..., Any]


def list_tools() -> list[str]:
    return [
        "analyze_music",
        "analyze_video",
        "propose_edit",
        "validate_edit",
        "set_transition",
        "burn_subtitles",
        "render",
    ]


def call_tool(name: str, payload: dict[str, Any]) -> Any:
    tools = _tools()
    if name not in tools:
        raise EditSchemaError("unknown tool")
    return tools[name](payload)


def _tools() -> dict[str, ToolFn]:
    return {
        "analyze_music": _analyze_music,
        "analyze_video": _analyze_video,
        "propose_edit": _propose_edit,
        "validate_edit": _validate_edit,
        "set_transition": _set_transition,
        "burn_subtitles": _burn_subtitles,
        "render": _render,
    }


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
    return attach_scene_vectors(scenes, 0, 1, window)


def _propose_edit(payload: dict[str, Any]) -> dict[str, Any]:
    return direct_edit(
        videos=payload.get("videos") or [],
        rhythm=payload.get("rhythm") or {},
        config=payload.get("config") or {},
        lyrics=payload.get("lyrics") or [],
    )


def _validate_edit(payload: dict[str, Any]) -> dict[str, Any]:
    return validate_edit(
        payload.get("plan") or {},
        payload.get("videos") or [],
        payload.get("duration"),
    )


def _set_transition(payload: dict[str, Any]) -> dict[str, Any]:
    plan = dict(payload.get("plan") or {})
    clips = [dict(item) for item in plan.get("clips") or []]
    index = int(payload.get("index"))
    transition = str(payload.get("transition") or "cut").strip().lower()
    if transition not in ALLOWED_TRANSITIONS:
        raise EditSchemaError("unsupported transition")
    if index < 0 or index >= len(clips):
        raise EditSchemaError("clip index out of range")
    clips[index]["transition"] = transition
    plan["clips"] = clips
    return validate_edit(plan, payload.get("videos") or [], payload.get("duration"))


def _burn_subtitles(payload: dict[str, Any]) -> dict[str, Any]:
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
