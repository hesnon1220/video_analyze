from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from pathlib import Path

from auto_amv.core.paths import ensure_within
from auto_amv.core.project_io import read_json, safe_file
from auto_amv.core.settings import get_settings
from auto_amv.pipeline.edit_schema import EditSchemaError

_sessions: OrderedDict[str, object] = OrderedDict()
_lock = threading.RLock()


def _read(path: Path, default=None):
    value = read_json(path, default)
    return default if value is None else value


def _resolve_project(project_id: str) -> dict:
    if not isinstance(project_id, str) or not re.fullmatch(r"[a-f0-9]{32}", project_id):
        raise EditSchemaError("invalid project id")
    settings = get_settings()
    project_dir = ensure_within(settings.output_dir / "projects" / project_id, settings.output_dir / "projects")
    project = _read(project_dir / "project.json", {})
    if project:
        if project.get("id") != project_id:
            raise EditSchemaError("project not found")
        job_id = project.get("active_job_id")
        if job_id:
            if job_id not in (project.get("job_ids") or []):
                raise EditSchemaError("project job not found")
            job_dir = ensure_within(settings.jobs_dir / str(job_id), settings.jobs_dir)
            job = _read(job_dir / "job.json", {})
            if not job or (job.get("project_id") and job.get("project_id") != project_id):
                raise EditSchemaError("project job not found")
            audio_name = (job.get("inputs") or {}).get("audio")
            audio_path = safe_file(job_dir / "input", audio_name)
            work_dir = job_dir / "work"
        else:
            item = (project.get("inputs") or {}).get("audio") or {}
            source_job = item.get("source_job")
            if source_job:
                if source_job not in (project.get("job_ids") or []):
                    raise EditSchemaError("project audio not found")
                input_dir = ensure_within(settings.jobs_dir / str(source_job), settings.jobs_dir) / "input"
            else:
                input_dir = project_dir / "input"
            audio_path = safe_file(input_dir, item.get("name"))
            work_dir = project_dir / "work"
    else:
        # Standalone jobs can also be addressed by their own identifier.
        job_dir = ensure_within(settings.jobs_dir / project_id, settings.jobs_dir)
        job = _read(job_dir / "job.json", {})
        if not job:
            raise EditSchemaError("project not found")
        audio_path = safe_file(job_dir / "input", (job.get("inputs") or {}).get("audio"))
        work_dir = job_dir / "work"

    if not audio_path.is_file():
        raise EditSchemaError("project audio not found")
    ensure_within(work_dir, work_dir.parent)

    from auto_amv.core.runtime_config import apply_pipeline_overlay, effective_llm, effective_resources, load_overlay

    overlay = load_overlay(settings)
    config = apply_pipeline_overlay(settings.pipeline_config(), overlay)
    if project:
        try:
            from auto_amv.core.project_settings import build_project_config

            snapshot = project.get("pipeline_snapshot")
            if isinstance(snapshot, dict):
                config = build_project_config(snapshot, project.get("edit_mode") or "balanced", project.get("settings") or {})
        except (KeyError, TypeError, ValueError):
            pass
    llm = effective_llm(settings, overlay)
    resources = effective_resources(settings, overlay)
    config["runtime"] = {
        "models_dir": str(settings.models_dir),
        "project_id": project_id,
        "llm_api_key": llm["api_key"],
        "llm_base_url": llm["base_url"],
        "llm_model": llm["model"],
        "llm_director": llm["director_mode"],
        "llm_max_tool_steps": llm["max_tool_steps"],
        "enable_gpu": bool(resources["enable_gpu"]),
        "cpu_threads": int(resources["cpu_threads"]),
        "worker_threads": int(resources["worker_threads"]),
    }
    rhythm = _read(work_dir / "rhythm.json", {})
    lyrics = _read(work_dir / "lyrics.json", [])
    if isinstance(lyrics, dict):
        lyrics = lyrics.get("lyrics") or lyrics.get("lines") or []
    if not isinstance(lyrics, list):
        lyrics = []
    from auto_amv.pipeline.overrides import apply_lyric_overrides, load_lyric_overrides

    lyrics = apply_lyric_overrides(lyrics, load_lyric_overrides(work_dir))
    options = {"project_id": project_id}
    if project:
        item = (project.get("inputs") or {}).get("audio") or {}
        if item.get("original_name"):
            options["original_filename"] = item["original_name"]
    return {
        "audio_path": audio_path,
        "work_dir": work_dir,
        "duration": float(rhythm.get("duration") or 0),
        "config": config,
        "lyrics": lyrics,
        "options": options,
    }


def call_subtitle_tool(name: str, payload: dict):
    from auto_amv.pipeline.auto_lyrics import LyricsSession, active_session

    if not isinstance(payload, dict):
        raise EditSchemaError("tool payload must be an object")
    project_id = payload.get("project_id")
    current = active_session()
    try:
        if current is not None:
            if project_id is not None and str(project_id) != current.project_id:
                raise EditSchemaError("project mismatch")
            return current.run_tool(name, dict(payload))

        if not project_id:
            raise EditSchemaError("project_id is required")
        with _lock:
            resolved = _resolve_project(str(project_id))
            stat = resolved["audio_path"].stat()
            key = json.dumps([
                project_id,
                str(resolved["audio_path"]),
                str(resolved["work_dir"]),
                stat.st_size,
                stat.st_mtime_ns,
            ])
            session = _sessions.get(key)
            if session is not None:
                import time

                if time.monotonic() - session.started > session.timeout:
                    session = None
            if session is None:
                session = LyricsSession(
                    resolved["audio_path"],
                    resolved["work_dir"],
                    resolved["duration"],
                    resolved["config"],
                    existing=resolved["lyrics"],
                    options=resolved["options"],
                )
                _sessions[key] = session
                while len(_sessions) > 8:
                    _sessions.popitem(last=False)
            _sessions.move_to_end(key)
            return session.run_tool(name, dict(payload))
    except EditSchemaError:
        raise
    except BaseException as exc:
        from auto_amv.pipeline.auto_lyrics import _Cancelled

        if isinstance(exc, _Cancelled):
            raise exc.original from None
        if isinstance(exc, Exception):
            raise EditSchemaError("subtitle tool failed or received invalid arguments") from None
        raise
