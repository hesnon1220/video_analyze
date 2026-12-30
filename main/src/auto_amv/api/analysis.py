from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


def load_public_analysis(job_dir: Path) -> Optional[dict[str, Any]]:
    work_dir = job_dir / "work"
    rhythm = _read_json(work_dir / "rhythm.json")
    plan = _read_json(work_dir / "edit_decision.json")
    lyrics = _read_json(work_dir / "lyrics.json") or []
    scenes = _read_json(work_dir / "scenes.json") or []
    timeline_qa = _read_json(work_dir / "timeline_qa" / "timeline_qa.json")
    fit_score = _read_json(work_dir / "fit_score.json")
    if rhythm is None and plan is None:
        return None

    videos = []
    public_scenes = []
    for item in scenes:
        item_scenes = item.get("scenes") or []
        videos.append(
            {
                "id": item.get("id"),
                "scene_count": len(item_scenes),
                "character_method": _character_method(item_scenes),
                "scene_method": _scene_method(item_scenes),
                "caption_source": _caption_source(item_scenes),
                "content_start": (item.get("content_window") or {}).get("start"),
                "content_end": (item.get("content_window") or {}).get("end"),
            }
        )
        for scene in item_scenes:
            public_scenes.append(
                {
                    "video_id": item.get("id"),
                    "id": scene.get("id"),
                    "start_time": scene.get("start_time"),
                    "end_time": scene.get("end_time"),
                    "shot_scale": scene.get("shot_scale"),
                    "mood": scene.get("mood"),
                    "motion": scene.get("motion"),
                    "caption": scene.get("caption"),
                    "scene_method": scene.get("scene_method"),
                }
            )

    clips = []
    for clip in (plan or {}).get("clips") or []:
        clips.append(
            {
                "index": clip.get("index"),
                "timeline_start": clip.get("timeline_start"),
                "timeline_end": clip.get("timeline_end"),
                "video_id": clip.get("video_id"),
                "scene_id": clip.get("scene_id"),
                "section": clip.get("section"),
                "caption": clip.get("caption"),
                "lyric": clip.get("lyric"),
            }
        )

    public_lyrics = []
    for line in lyrics:
        public_lyrics.append(
            {
                "start": line.get("start"),
                "end": line.get("end"),
                "text": line.get("text"),
            }
        )

    return {
        "bpm": (rhythm or {}).get("bpm"),
        "duration": (rhythm or {}).get("duration"),
        "analysis_source": (rhythm or {}).get("analysis_source") or "mix",
        "vocals_isolated": bool((rhythm or {}).get("vocals_isolated")),
        "lyric_alignment": (rhythm or {}).get("lyric_alignment") or "timed",
        "beat_source": (rhythm or {}).get("beat_source") or "librosa",
        "structure_source": (rhythm or {}).get("structure_source") or "heuristic",
        "sections": [
            {
                "start": item.get("start"),
                "end": item.get("end"),
                "label": item.get("label"),
            }
            for item in ((rhythm or {}).get("sections") or [])
        ],
        "videos": videos,
        "scenes": public_scenes,
        "clips": clips,
        "lyrics": public_lyrics,
        "refine": None
        if not isinstance(fit_score, dict)
        else {
            "total": fit_score.get("total"),
            "rhythm": fit_score.get("rhythm"),
            "continuity": fit_score.get("continuity"),
            "color": fit_score.get("color"),
            "spectrum": fit_score.get("spectrum"),
            "flash_count": fit_score.get("flash_count"),
            "rounds": fit_score.get("rounds"),
            "converged": fit_score.get("converged"),
        },
        "timeline_qa": None
        if not isinstance(timeline_qa, dict)
        else {
            "flash_count": timeline_qa.get("flash_count"),
            "offbeat_planned": timeline_qa.get("offbeat_planned"),
            "offbeat_detected": timeline_qa.get("offbeat_detected"),
            "missed_cuts": timeline_qa.get("missed_cuts"),
            "missed_onsets": timeline_qa.get("missed_onsets"),
            "flash_islands": timeline_qa.get("flash_islands") or [],
            "charts": timeline_qa.get("charts") or {},
        },
    }


def _scene_method(scenes: list[dict[str, Any]]) -> str:
    methods = {str(scene.get("scene_method") or "") for scene in scenes}
    methods.discard("")
    if "transnet" in methods:
        return "transnet"
    if "histogram" in methods:
        return "histogram"
    return "unknown"


def _caption_source(scenes: list[dict[str, Any]]) -> str:
    sources = {str(scene.get("caption_source") or "") for scene in scenes}
    sources.discard("")
    if "vlm" in sources:
        return "vlm"
    if "heuristic" in sources:
        return "heuristic"
    return "none"


def _character_method(scenes: list[dict[str, Any]]) -> str:
    methods = {str(scene.get("character_method") or "") for scene in scenes}
    methods.discard("")
    for detector in ("yolox", "yolo"):
        if detector in methods:
            return detector
    if "center" in methods:
        return "center"
    return "none"


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
