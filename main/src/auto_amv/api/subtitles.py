"""Dedicated project subtitle editing and generation API."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from auto_amv.core.portable import replace_file
from auto_amv.api import review
from auto_amv.core.cancellation import JobCancelled, cancellation_scope
from auto_amv.core.project_io import LOCK, read_json, safe_file, transaction, write_json
from auto_amv.pipeline.lyric_data import clean_metadata, distribute_words, validate_lines
from auto_amv.pipeline.subtitles import (
    DEFAULTS,
    FONTS,
    layout_events,
    legacy_settings,
    output_mode,
    validate_settings,
    write_styled_ass,
)

logger = logging.getLogger(__name__)
_TASKS: dict[str, threading.Event] = {}
_PREVIEW_LOCKS = [threading.Lock() for _ in range(16)]


def project_subtitles(service: Any, project: dict[str, Any], job: dict[str, Any] | None) -> dict[str, Any]:
    config = service.config(project, job)
    stored = (project.get("settings", {}).get("params") or {}).get("subtitles")
    if isinstance(stored, dict):
        return {**deepcopy(DEFAULTS), **deepcopy(stored)}
    result = (job or {}).get("result") or {}
    return legacy_settings(config.get("render") or {}, result)


def generating(directory: Path) -> bool:
    return str(directory.resolve()) in _TASKS


def _version(settings: dict[str, Any], lyrics: list[dict[str, Any]]) -> str:
    raw = json.dumps({"settings": settings, "lyrics": lyrics}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _clock(value: float, separator: str = ",") -> str:
    ms = max(0, int(round(value * 1000)))
    hours, rest = divmod(ms, 3600000)
    minutes, rest = divmod(rest, 60000)
    seconds, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{ms:03d}"


def _parse_clock(value: str) -> float:
    parts = value.strip().replace(",", ".").split(":")
    total = 0.0
    for part in parts:
        total = total * 60 + float(part)
    return total


def import_lines(content: str, filename: str, duration: float, rhythm: dict[str, Any]) -> list[dict[str, Any]]:
    from auto_amv.pipeline.lyrics import parse_lyrics

    suffix = Path(filename).suffix.lower() or ".txt"
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[dict[str, Any]] = []
    if suffix in {".srt", ".vtt"}:
        pattern = re.compile(
            r"((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3})[^\n]*\n(.*?)(?:\n\s*\n|\Z)",
            re.S,
        )
        for match in pattern.finditer(content):
            text = re.sub(r"<[^>]+>", "", match.group(3)).strip()
            if text:
                lines.append({"start": _parse_clock(match.group(1)), "end": _parse_clock(match.group(2)), "text": text.replace("\n", " ")})
    elif suffix in {".ass", ".ssa"}:
        for raw in content.split("\n"):
            if not raw.startswith("Dialogue:"):
                continue
            parts = raw.split(":", 1)[1].split(",", 9)
            if len(parts) < 10:
                continue
            text = re.sub(r"\{[^}]*\}", "", parts[9]).replace(r"\N", " ").replace(r"\n", " ").strip()
            if text:
                lines.append({"start": _parse_clock(parts[1]), "end": _parse_clock(parts[2]), "text": text})
    elif suffix in {".txt", ".lrc", ".json"}:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ("import" + suffix)
            path.write_text(content, encoding="utf-8")
            alignment = {
                "vocal_activity": rhythm.get("vocal_activity") or [],
                "energy_curve": rhythm.get("energy_curve") or [],
                "sections": rhythm.get("sections") or [],
            }
            lines = parse_lyrics(path, duration, alignment=alignment)
    else:
        raise ValueError("支援 TXT、LRC、JSON、SRT、VTT、ASS 與 SSA 字幕")

    result = []
    for line in lines:
        start = max(0.0, float(line["start"]))
        if duration and start >= duration:
            continue
        end = float(line.get("end") or start + 1)
        if duration:
            end = min(end, duration)
        if end - start < 0.2:
            end = min(duration, start + 0.2) if duration else start + 0.2
            if end - start < 0.2:
                start = max(0.0, end - 0.2)
        text = str(line.get("text") or "").strip()
        if not text:
            continue
        for offset in range(0, len(text), 200):
            chunk = text[offset : offset + 200]
            item = {"id": uuid.uuid4().hex[:12], "start": round(start, 3), "end": round(end, 3), "text": chunk, "source": "import"}
            if len(text) > 200:
                count = (len(text) + 199) // 200
                part = offset // 200
                item["start"] = round(start + (end - start) * part / count, 3)
                item["end"] = round(start + (end - start) * (part + 1) / count, 3)
            result.append(item)
    if not result:
        raise ValueError("沒有讀到可用的字幕")
    return sorted(result, key=lambda item: item["start"])


def normalize_generated(lines: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    result = []
    for raw in lines:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()[:200]
        if not text:
            continue
        try:
            start = max(0.0, float(raw.get("start") or 0))
            end = float(raw.get("end") or 0)
        except (TypeError, ValueError):
            continue
        if duration:
            if start >= duration:
                continue
            end = min(end, duration)
        if end - start < 0.2:
            end = start + 0.2
            if duration and end > duration:
                end = duration
                start = max(0.0, end - 0.2)
        item = {"id": str(raw.get("id") or uuid.uuid4().hex[:12]), "start": round(start, 3), "end": round(end, 3), "text": text}
        try:
            item.update(clean_metadata(raw))
        except ValueError:
            pass
        for key in ("x", "y"):
            if raw.get(key) is not None:
                item[key] = raw[key]
        result.append(item)
    return sorted(result, key=lambda item: item["start"])


def merge_locked(current: list[dict[str, Any]], generated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    locked = [deepcopy(line) for line in current if line.get("locked") or line.get("source") == "manual"]
    if not locked:
        return generated
    kept = []
    for line in generated:
        overlap = any(
            min(float(line["end"]), float(old["end"])) - max(float(line["start"]), float(old["start"])) > 0.05
            for old in locked
        )
        if not overlap:
            kept.append(line)
    return sorted(kept + locked, key=lambda item: float(item["start"]))


def create_subtitle_router(service: Any) -> APIRouter:
    from auto_amv.api.projects import ProjectRoute, body_of

    router = APIRouter(route_class=ProjectRoute)
    store = service.store

    def get(project_id: str, request: Request | None = None, write: bool = False):
        project = service.mutable(project_id) if write else service.get(project_id)
        if write and project.get("status") == "completed":
            raise HTTPException(status_code=409, detail="專案已完成，請先改回進行中")
        requested = request.query_params.get("job_id") if request is not None else None
        job = service.job(project, requested)
        if write and job["id"] != project.get("active_job_id"):
            raise HTTPException(status_code=409, detail="請先切換到這個工作版本再編輯")
        return project, job, store.directory(job["id"])

    def duration_of(directory: Path) -> float:
        rhythm = read_json(directory / "work" / "rhythm.json", {}) or {}
        return float(rhythm.get("duration") or 0)

    def task_state(directory: Path) -> dict[str, Any]:
        state = read_json(directory / "work" / "subtitle_task.json", {}) or {}
        if state.get("status") == "running" and not generating(directory):
            state = {**state, "status": "failed", "message": "字幕處理已中斷，請重新執行"}
        return state

    def response(project: dict[str, Any], job: dict[str, Any], directory: Path) -> dict[str, Any]:
        settings = project_subtitles(service, project, job)
        lyrics = review.load_lyrics(directory)
        config = service.config(project, job)
        render = config.get("render") or {}
        width, height = int(render.get("width") or 1280), int(render.get("height") or 720)
        clean = directory / "work" / "render" / "video_only.mp4"
        film = service.film(job["id"])
        audio = ((project.get("inputs") or {}).get("audio") or {})
        return service.clean(
            {
                "settings": settings,
                "lyrics": lyrics,
                "version": _version(settings, lyrics),
                "duration": duration_of(directory),
                "width": width,
                "height": height,
                "fonts": list(FONTS),
                "events": layout_events(lyrics, settings, width, height),
                "task": task_state(directory),
                "can_undo": (directory / "work" / "subtitle_previous.json").is_file(),
                "has_clean_video": clean.is_file(),
                "has_film": film is not None,
                "film_container": film.suffix.lower().lstrip(".") if film else "",
                "audio_name": audio.get("original_name") or audio.get("name") or "",
                "subtitle_output": output_mode(render),
            }
        )

    def save_lines(directory: Path, job_id: str, lines: list[dict[str, Any]]) -> None:
        write_json(
            directory / "work" / "lyric_overrides.json",
            {"job_id": job_id, "replace": True, "lyrics": lines},
        )

    def check_version(payload: dict[str, Any], project: dict[str, Any], job: dict[str, Any], directory: Path) -> None:
        expected = payload.get("version")
        if expected is not None:
            actual = _version(project_subtitles(service, project, job), review.load_lyrics(directory))
            if expected != actual:
                raise HTTPException(status_code=409, detail="字幕已被其他操作更新，請重新載入後再修改")

    def runtime_config(project: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        config = service.config(project, job)
        try:
            worker_config, _ = service.worker._job_config(job)
            config["runtime"] = dict(worker_config.get("runtime") or {})
        except Exception:
            logger.exception("Unable to load runtime settings for subtitles")
            raise HTTPException(status_code=500, detail="無法讀取字幕處理設定")
        return config

    @router.get("/{project_id}/subtitles")
    def read_subtitles(project_id: str, request: Request):
        with LOCK:
            project, job, directory = get(project_id, request)
            return response(project, job, directory)

    @router.put("/{project_id}/subtitles")
    async def save_subtitles(project_id: str, request: Request):
        payload = await body_of(request)

        def run():
            with LOCK:
                project, job, directory = get(project_id, request, write=True)
                unknown = set(payload) - {"settings", "lyrics", "version"}
                if unknown:
                    raise HTTPException(status_code=400, detail="包含不支援的字幕欄位")
                check_version(payload, project, job, directory)
                before = project_subtitles(service, project, job)
                old_lines = review.load_lyrics(directory)
                try:
                    incoming = validate_settings(payload.get("settings") or {})
                    lines = validate_lines(payload["lyrics"], duration_of(directory)) if "lyrics" in payload else old_lines
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                settings = {**before, **incoming}
                paths = [
                    service.directory(project_id) / "project.json",
                    directory / "work" / "lyric_overrides.json",
                    directory / "job.json",
                ]
                with transaction(paths):
                    project["settings"].setdefault("params", {})["subtitles"] = settings
                    if "lyrics" in payload:
                        save_lines(directory, job["id"], lines)
                    ignored = {"title", "artist", "auto_generate", "reading_dict", "language"}
                    visual_before = {k: v for k, v in before.items() if k not in ignored}
                    visual_after = {k: v for k, v in settings.items() if k not in ignored}
                    if visual_before != visual_after or lines != old_lines:
                        store.update(job["id"], render_pending=True)
                    service.save(project)
                return response(service.get(project_id), store.get(job["id"]), directory)

        return await run_in_threadpool(run)

    @router.post("/{project_id}/subtitles/preview")
    async def preview_subtitles(project_id: str, request: Request):
        payload = await body_of(request)
        with LOCK:
            project, job, directory = get(project_id, request)
            try:
                settings = {**project_subtitles(service, project, job), **validate_settings(payload.get("settings") or {})}
                lines = payload.get("lyrics")
                if lines is None:
                    lines = review.load_lyrics(directory)
                else:
                    lines = validate_lines(lines, duration_of(directory), sort=False)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            render = service.config(project, job).get("render") or {}
            width, height = int(render.get("width") or 1280), int(render.get("height") or 720)
            return {"events": layout_events(lines, settings, width, height), "lyrics": lines}

    @router.post("/{project_id}/subtitles/import")
    async def import_subtitles(project_id: str, request: Request):
        payload = await body_of(request)
        with LOCK:
            _, _, directory = get(project_id, request, write=True)
            content = payload.get("content")
            if not isinstance(content, str) or not content.strip() or len(content) > 1_000_000:
                raise HTTPException(status_code=400, detail="請提供 1 MB 以內的字幕內容")
            rhythm = read_json(directory / "work" / "rhythm.json", {}) or {}
            try:
                lines = import_lines(content, str(payload.get("filename") or "lyrics.txt"), duration_of(directory), rhythm)
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=f"無法匯入字幕：{exc}") from exc
            return {"lyrics": lines}

    @router.post("/{project_id}/subtitles/annotate")
    async def annotate(project_id: str, request: Request):
        payload = await body_of(request)
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            settings = project_subtitles(service, project, job)
            try:
                lines = validate_lines(payload.get("lyrics", review.load_lyrics(directory)), duration_of(directory))
                settings.update(validate_settings(payload.get("settings") or {}))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            config = runtime_config(project, job)

        def run():
            from auto_amv.pipeline import auto_lyrics

            try:
                if payload.get("translate"):
                    result = auto_lyrics.translate_lyrics(lines, config)
                else:
                    annotation = settings.get("annotation") or "none"
                    if annotation == "none":
                        annotation = "auto"
                    prepared = []
                    for line in lines:
                        item = deepcopy(line)
                        if not item.get("words") or "".join(w.get("text", "") for w in item["words"]) != item["text"]:
                            item["words"] = distribute_words(item["text"], item["start"], item["end"])
                        prepared.append(item)
                    result = auto_lyrics.annotate_lyrics(
                        prepared,
                        language=settings.get("language", "auto"),
                        annotation=annotation,
                        reading_dict=settings.get("reading_dict") or {},
                        web_readings=auto_lyrics.saved_readings(directory / "work"),
                    )
                return {"lyrics": result}
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("Subtitle annotation failed")
                raise HTTPException(status_code=500, detail="標音或翻譯失敗，請稍後再試") from exc

        return await run_in_threadpool(run)

    @router.post("/{project_id}/subtitles/search")
    async def search(project_id: str, request: Request):
        payload = await body_of(request)
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            duration = duration_of(directory)
            config = service.config(project, job)
            language = str(project_subtitles(service, project, job).get("language") or "auto")
        title = str(payload.get("title") or "").strip()[:200]
        artist = str(payload.get("artist") or "").strip()[:200]
        query = str(payload.get("query") or "").strip()[:2000]
        audio_name = (job.get("inputs") or {}).get("audio")
        audio_input = (project.get("inputs") or {}).get("audio") or {}

        def run():
            from auto_amv.pipeline import auto_lyrics
            from auto_amv.pipeline import auto_lyrics_audio as speech
            from auto_amv.pipeline import auto_lyrics_web as web

            name, singer = title, artist
            if not query and not name and audio_name:
                audio = safe_file(directory / "input", audio_name)
                if audio.is_file():
                    meta = speech.metadata(
                        audio, {"artist": singer, "original_filename": str(audio_input.get("original_name") or "")}, {})
                    name, singer = meta["title"], meta["artist"]
            term = query or " ".join(x for x in (name, singer) if x)
            if not term:
                raise HTTPException(status_code=400, detail="請輸入歌曲名稱或搜尋內容")
            linked = web.is_url(term)
            try:
                candidates = auto_lyrics.search_lyrics(
                    term, title="" if query else name, artist="" if query else singer, duration=duration,
                    config=config, broad=payload.get("broad") is True, language=language)
            except web.WebError as exc:
                if linked:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                logger.warning("Lyric search failed: %s", type(exc).__name__)
                raise HTTPException(status_code=502, detail="網路搜尋歌詞失敗，請稍後再試") from exc
            except Exception as exc:
                logger.warning("Lyric search failed: %s", type(exc).__name__)
                raise HTTPException(status_code=502, detail="網路搜尋歌詞失敗，請稍後再試") from exc
            return {"candidates": candidates, "title": name, "artist": singer}

        return await run_in_threadpool(run)

    @router.get("/{project_id}/subtitles/task")
    def get_task(project_id: str, request: Request):
        with LOCK:
            _, _, directory = get(project_id, request)
            return service.clean(task_state(directory))

    @router.post("/{project_id}/subtitles/generate")
    async def generate(project_id: str, request: Request):
        payload = await body_of(request, optional=True)
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            key = str(directory.resolve())
            if key in _TASKS:
                raise HTTPException(status_code=409, detail="字幕正在處理中")
            settings = project_subtitles(service, project, job)
            mode = str(payload.get("mode") or "auto")
            if mode not in {"auto", "web", "asr", "align"}:
                raise HTTPException(status_code=400, detail="不支援的字幕產生方式")
            current = review.load_lyrics(directory)
            if mode == "align" and not current:
                raise HTTPException(status_code=400, detail="目前沒有可對齊的歌詞")
            audio_name = (job.get("inputs") or {}).get("audio")
            audio = safe_file(directory / "input", audio_name)
            if not audio.is_file():
                raise HTTPException(status_code=404, detail="找不到這個專案的音樂")
            config = runtime_config(project, job)
            duration = duration_of(directory)
            audio_input = (project.get("inputs") or {}).get("audio") or {}
            original_name = str(audio_input.get("original_name") or "")
            title = str(payload.get("title") if payload.get("title") is not None else settings.get("title") or "").strip()[:200]
            artist = str(payload.get("artist") if payload.get("artist") is not None else settings.get("artist") or "").strip()[:200]
            annotation = settings.get("annotation") or "none"
            options = {
                "project_id": project_id,
                "original_filename": original_name,
                "title": title,
                "artist": artist,
                "language": settings.get("language", "auto"),
                "mode": mode,
                "annotation": annotation if annotation != "none" else "auto",
                "reading_dict": settings.get("reading_dict") or {},
                "enable_gpu": bool((config.get("runtime") or {}).get("enable_gpu", True)),
            }
            if payload.get("candidate_id") is not None:
                options["candidate_id"] = str(payload["candidate_id"])
            if isinstance(payload.get("candidate"), dict):
                candidate = payload["candidate"]
                options["candidate"] = {
                    k: candidate[k]
                    for k in ("id", "title", "artist", "duration", "source", "url", "synced", "text", "lyrics", "synced_lyrics", "plain_lyrics", "album", "version", "instrumental", "readings")
                    if k in candidate
                }
            cancel = threading.Event()
            _TASKS[key] = cancel
            task_path = directory / "work" / "subtitle_task.json"
            cancel_path = directory / "work" / "subtitle_cancel.requested"
            cancel_path.unlink(missing_ok=True)
            task_id = uuid.uuid4().hex
            state = {"id": task_id, "status": "running", "progress": 0, "message": "準備產生字幕", "mode": mode}
            write_json(task_path, state)
            base_version = _version(settings, current)

        def progress(percent: int, message: str) -> None:
            if cancel.is_set():
                raise JobCancelled("字幕處理已取消")
            with LOCK:
                current_state = read_json(task_path, {}) or {}
                current_state.update(progress=max(0, min(99, int(percent))), message=str(message))
                write_json(task_path, current_state)

        def check() -> None:
            if cancel.is_set():
                raise JobCancelled("字幕處理已取消")

        def run() -> None:
            from contextlib import ExitStack

            from auto_amv.core import machine
            from auto_amv.core.cancellation import guard_scope

            try:
                from auto_amv.pipeline import auto_lyrics

                with ExitStack() as stack, cancellation_scope(cancel_path):
                    guard = machine.active_guard()
                    if guard is not None:
                        guard.check_start(machine.estimate_disk(duration, {}, analyze_only=True))
                        stack.enter_context(guard.working())
                        stack.enter_context(guard_scope())
                    result = auto_lyrics.generate_lyrics(
                        audio,
                        directory / "work",
                        duration,
                        config,
                        existing=current if mode == "align" else None,
                        options=options,
                        progress=progress,
                        cancel=check,
                    )
                    lines = normalize_generated(result.get("lyrics") or [], duration)
                    from auto_amv.pipeline import embeddings

                    if embeddings.lyrics_pending(directory / "work", lines):
                        progress(99, "準備歌詞與畫面的配對")
                        scenes = read_json(directory / "work" / "scenes.json", []) or []
                        embeddings.catch_up_lyrics(directory / "work", scenes, lines, config)
                check()
                final = {
                    "id": task_id,
                    "status": "succeeded",
                    "progress": 100,
                    "message": "字幕草稿已產生，請檢查後套用" if lines else "未偵測到可產生字幕的歌詞",
                    "mode": mode,
                    "lyrics": lines,
                    "source": result.get("source") or "",
                    "language": result.get("language") or "",
                    "warnings": result.get("warnings") or [],
                    "candidates": result.get("candidates") or [],
                    "title": result.get("title") or "",
                    "artist": result.get("artist") or "",
                    "base_version": base_version,
                }
            except JobCancelled:
                final = {"id": task_id, "status": "cancelled", "progress": 0, "message": "字幕處理已取消"}
            except (machine.ResourceStop, machine.ResourceInterrupt) as exc:
                final = {"id": task_id, "status": "failed", "progress": 0, "message": str(exc)}
            except Exception as exc:
                logger.exception("Automatic subtitle generation failed")
                message = str(exc) if isinstance(exc, ValueError) else "自動產生字幕失敗，請稍後再試"
                final = {"id": task_id, "status": "failed", "progress": 0, "message": message[:300]}
            with LOCK:
                try:
                    write_json(task_path, service.clean(final))
                finally:
                    cancel_path.unlink(missing_ok=True)
                    _TASKS.pop(key, None)

        threading.Thread(target=run, name=f"subtitles-{job['id'][:8]}", daemon=True).start()
        return state

    @router.post("/{project_id}/subtitles/cancel")
    def cancel_generation(project_id: str, request: Request):
        with LOCK:
            _, _, directory = get(project_id, request)
            event = _TASKS.get(str(directory.resolve()))
            if event is not None:
                event.set()
                (directory / "work" / "subtitle_cancel.requested").write_text("1", encoding="utf-8")
            return {"ok": True}

    @router.post("/{project_id}/subtitles/apply")
    async def apply_generated(project_id: str, request: Request):
        payload = await body_of(request, optional=True)
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            state = task_state(directory)
            if state.get("status") != "succeeded" or not state.get("lyrics"):
                raise HTTPException(status_code=409, detail="沒有可套用的字幕草稿")
            current = review.load_lyrics(directory)
            generated = validate_lines(state["lyrics"], duration_of(directory))
            lines = merge_locked(current, generated) if payload.get("preserve_locked", True) else generated
            paths = [
                directory / "work" / "lyric_overrides.json",
                directory / "work" / "subtitle_previous.json",
                directory / "work" / "subtitle_task.json",
                directory / "job.json",
                service.directory(project_id) / "project.json",
            ]
            with transaction(paths):
                write_json(directory / "work" / "subtitle_previous.json", {"lyrics": current})
                save_lines(directory, job["id"], lines)
                state["status"] = "applied"
                state["message"] = "已套用字幕草稿"
                write_json(directory / "work" / "subtitle_task.json", state)
                store.update(job["id"], render_pending=True)
                service.save(project, "subtitles", "已套用自動產生的字幕", job["id"])
            return response(service.get(project_id), store.get(job["id"]), directory)

    @router.post("/{project_id}/subtitles/discard")
    def discard_generated(project_id: str, request: Request):
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            if generating(directory):
                raise HTTPException(status_code=409, detail="字幕正在處理中")
            (directory / "work" / "subtitle_task.json").unlink(missing_ok=True)
            return response(project, job, directory)

    @router.post("/{project_id}/subtitles/undo")
    def undo(project_id: str, request: Request):
        with LOCK:
            project, job, directory = get(project_id, request, write=True)
            path = directory / "work" / "subtitle_previous.json"
            previous = read_json(path)
            if not isinstance(previous, dict):
                raise HTTPException(status_code=409, detail="沒有可復原的字幕版本")
            current = review.load_lyrics(directory)
            save_lines(directory, job["id"], previous.get("lyrics") or [])
            write_json(path, {"lyrics": current})
            store.update(job["id"], render_pending=True)
            service.save(project, "subtitles", "已復原上一版字幕", job["id"])
            return response(service.get(project_id), store.get(job["id"]), directory)

    @router.get("/{project_id}/subtitles/download")
    def download(project_id: str, request: Request, format: str = "ass"):
        with LOCK:
            project, job, directory = get(project_id, request)
            settings = project_subtitles(service, project, job)
            lines = review.load_lyrics(directory)
            render = service.config(project, job).get("render") or {}
            width, height = int(render.get("width") or 1280), int(render.get("height") or 720)
        if not lines:
            raise HTTPException(status_code=404, detail="這個專案沒有字幕")
        if format == "ass":
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "lyrics.ass"
                write_styled_ass(lines, path, width, height, settings)
                content = path.read_text(encoding="utf-8")
        elif format in {"srt", "lrc"}:
            output = []
            for count, event in enumerate(layout_events(lines, settings, width, height), 1):
                line = lines[event["index"]]
                text = str(line["text"])
                if settings.get("layout") == "bilingual" and line.get("translation"):
                    text += "\n" + str(line["translation"])
                if format == "srt":
                    output.append(f"{count}\n{_clock(event['start'])} --> {_clock(event['end'])}\n{text}\n")
                else:
                    cs = int(round(event["start"] * 100))
                    minutes, rest = divmod(cs, 6000)
                    seconds, cs = divmod(rest, 100)
                    output.append(f"[{minutes:02d}:{seconds:02d}.{cs:02d}]{text.replace(chr(10), ' ')}")
            content = "\n".join(output) + "\n"
        else:
            raise HTTPException(status_code=400, detail="不支援的字幕格式")
        return Response(
            content=content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="subtitles.{format}"'},
        )

    @router.get("/{project_id}/subtitles/clean-video")
    def clean_video(project_id: str, request: Request):
        _, _, directory = get(project_id, request)
        path = directory / "work" / "render" / "video_only.mp4"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="找不到無字幕的預覽畫面")
        return FileResponse(path, media_type="video/mp4")

    @router.get("/{project_id}/subtitles/preview-video")
    def preview_video(project_id: str, request: Request, final: bool = False):
        from auto_amv.pipeline.probe import MediaProbeError, run_command

        _, job, directory = get(project_id, request)
        film = service.film(job["id"])
        clean = directory / "work" / "render" / "video_only.mp4"
        if final and film is not None and film.suffix.lower() == ".mp4":
            return FileResponse(film, media_type="video/mp4")

        use_film = bool(final and film is not None)
        video = film if use_film else clean
        if video is None or not video.is_file():
            raise HTTPException(status_code=404, detail="找不到可預覽的影片")

        audio = safe_file(directory / "input", (job.get("inputs") or {}).get("audio"))
        kind = "final" if use_film else "clean"
        cache = directory / "work" / f"subtitle_preview_{kind}.mp4"
        stamp = directory / "work" / f"subtitle_preview_{kind}.json"
        lock = _PREVIEW_LOCKS[int(hashlib.sha256(str(directory).encode()).hexdigest()[:4], 16) % len(_PREVIEW_LOCKS)]
        with lock:
            stat = video.stat()
            key = f"{video.name}:{stat.st_size}:{stat.st_mtime_ns}"
            saved = read_json(stamp, {}) or {}
            if cache.is_file() and saved.get("key") == key:
                return FileResponse(cache, media_type="video/mp4")
            if job.get("status") in {"queued", "running"}:
                if cache.is_file():
                    return FileResponse(cache, media_type="video/mp4")
                raise HTTPException(status_code=409, detail="影片正在渲染，完成後即可預覽")

            def probe_codecs(path: Path) -> dict[str, dict[str, Any]]:
                completed = run_command(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                    timeout=30,
                )
                streams = json.loads(completed.stdout or "{}").get("streams") or []
                result: dict[str, dict[str, Any]] = {}
                for stream in streams:
                    result.setdefault(str(stream.get("codec_type")), stream)
                return result

            temporary = cache.with_name(f".{cache.stem}.{uuid.uuid4().hex}.mp4")
            try:
                info = probe_codecs(video)
                v = info.get("video") or {}
                video_args = (
                    ["-c:v", "copy"]
                    if v.get("codec_name") == "h264" and v.get("pix_fmt") in {"yuv420p", "yuvj420p"}
                    else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
                )
                command = ["ffmpeg", "-y", "-v", "error", "-i", str(video)]
                if use_film and "audio" in info:
                    audio_info = info["audio"]
                    command += ["-map", "0:v:0", "-map", "0:a:0"]
                elif audio.is_file():
                    audio_info = probe_codecs(audio).get("audio") or {}
                    command += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0?"]
                else:
                    audio_info = {}
                    command += ["-map", "0:v:0"]
                audio_args = ["-c:a", "copy"] if audio_info.get("codec_name") == "aac" else ["-c:a", "aac", "-b:a", "160k"]
                command += [
                    *video_args,
                    *audio_args,
                    "-t", f"{float(v.get('duration') or 0) or _media_duration(video):.3f}",
                    "-movflags", "+faststart",
                    str(temporary),
                ]
                run_command(command, timeout=1800)
                replace_file(temporary, cache)
                write_json(stamp, {"key": key})
            except (MediaProbeError, ValueError) as exc:
                logger.warning("Unable to create subtitle preview: %s", type(exc).__name__)
                raise HTTPException(status_code=422, detail="無法產生瀏覽器預覽影片") from exc
            finally:
                temporary.unlink(missing_ok=True)
        return FileResponse(cache, media_type="video/mp4")

    return router


def _media_duration(path: Path) -> float:
    from auto_amv.pipeline.probe import probe_media

    return float(probe_media(path).get("duration") or 0)
