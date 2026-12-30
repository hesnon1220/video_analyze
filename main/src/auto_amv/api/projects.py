from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import mimetypes
import os
import re
import shutil
import subprocess
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from auto_amv.core.portable import replace_file, run_process as run_tool
from auto_amv.api import review
from auto_amv.api.analysis import load_analysis_notes, scene_tags
from auto_amv.api.uploads import save_upload
from auto_amv.core.exports import film_mime
from auto_amv.core.media_types import AUDIO_EXTENSIONS, LYRICS_EXTENSIONS, VIDEO_EXTENSIONS
from auto_amv.core.paths import PathSandboxError, new_id
from auto_amv.core.project_io import LOCK, read_json, safe_file, transaction, write_json
from auto_amv.core.project_settings import merge_project_settings
from auto_amv.core.public_errors import public_upload_error
from auto_amv.core.runtime_config import SettingsError
from auto_amv.jobs.projects import ACTIVE, READONLY, ProjectService, basename, light_videos
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline.overrides import apply_scene_overrides, load_scene_overrides
from auto_amv.pipeline.probe import probe_media
from auto_amv.pipeline.styles import normalize_style

_MEDIA_LIMIT = threading.BoundedSemaphore(3)
_CACHE_LOCKS = [threading.Lock() for _ in range(16)]

EDIT_FILES = (
    "cut_segments.json",
    "scene_overrides.json",
    "project_materials.json",
    "edit_decision.json",
    "edit_decision.review.bak.json",
    "review.json",
    "beat_overrides.json",
    "section_overrides.json",
    "lyric_overrides.json",
)


class ProjectRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            try:
                return await original(request)
            except HTTPException:
                raise
            except edit.EditConflict as exc:
                if exc.conflicts:
                    detail: Any = {"message": str(exc), "conflicts": exc.conflicts}
                else:
                    detail = str(exc)
                raise HTTPException(status_code=exc.status, detail=detail) from exc
            except review.ReviewError as exc:
                message = review.public_review_error(exc)
                detail = {"message": message, "conflicts": exc.conflicts} if exc.conflicts else message
                raise HTTPException(status_code=409, detail=detail) from exc
            except PathSandboxError as exc:
                raise HTTPException(status_code=404, detail="找不到專案素材") from exc
            except SettingsError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=500, detail="專案檔案讀寫失敗") from exc

        return handler


async def body_of(request: Request, optional: bool = False) -> dict[str, Any]:
    raw = await request.body()
    if not raw and optional:
        return {}
    try:
        payload = json.loads(raw or b"{}")
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="JSON 格式無效") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="請求內容必須是物件")
    return payload


def clean_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(status_code=400, detail="請輸入專案名稱")
    value = value.strip()
    if len(value) > 120:
        raise HTTPException(status_code=400, detail="專案名稱請縮到 120 字以內")
    return value


def clean_mode(value: Any) -> str:
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail="不支援的剪輯風格")
    try:
        return normalize_style(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_router(service: ProjectService) -> APIRouter:
    router = APIRouter(prefix="/api/projects", route_class=ProjectRoute)
    store = service.store
    settings = service.settings

    def context(project_id: str, request: Optional[Request] = None, write: bool = False, revision: Any = None):
        project = service.mutable(project_id, revision) if write else service.get(project_id)
        requested = request.query_params.get("job_id") if request is not None else None
        job = service.job(project, requested)
        if write and requested and requested != project.get("active_job_id"):
            raise HTTPException(status_code=409, detail="請先切換到這個工作版本再編輯")
        return project, job, store.directory(job["id"])

    def editable_context(project_id: str, payload: dict[str, Any], request: Optional[Request] = None):
        project = service.mutable(project_id, payload.get("revision"))
        requested = payload.get("job_id")
        if request is not None and requested is None:
            requested = request.query_params.get("job_id")
        job = service.job(project, requested)
        if job["id"] != project.get("active_job_id"):
            raise HTTPException(status_code=409, detail="請先切換到這個工作版本再編輯")
        return project, job, store.directory(job["id"])

    def files_for(project: dict[str, Any], directory: Path, job: Optional[dict[str, Any]] = None) -> list[Path]:
        paths = [directory / "work" / name for name in EDIT_FILES]
        paths.append(service.directory(project["id"]) / "project.json")
        if job is not None:
            paths.extend([directory / "job.json", directory / "pipeline_snapshot.json"])
        return paths

    def cuts_response(project: dict[str, Any], directory: Path, cuts: dict[str, Any]) -> dict[str, Any]:
        return service.clean(
            {
                "revision": project["revision"],
                "duration": edit.duration_of(directory),
                "pending": bool(cuts.get("pending")),
                "segments": cuts["segments"],
                "conflicts": cuts.get("conflicts") or [],
                "min_duration": edit.MIN_CUT,
            }
        )

    def materials_response(project: dict[str, Any], job: dict[str, Any], directory: Path) -> dict[str, Any]:
        videos = light_videos(directory)
        if not videos:
            raise HTTPException(status_code=409, detail="分析結果尚未完成")
        overrides = load_scene_overrides(directory / "work")
        lookup = {edit.key_of(item): item for item in overrides}
        effective = apply_scene_overrides(videos, overrides)
        plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
        clips = plan.get("clips") or []
        used: dict[tuple[str, int], list[int]] = {}
        for index, clip in enumerate(clips):
            used.setdefault(edit.key_of(clip), []).append(index)
        job_inputs = job.get("inputs") or {}
        meta = {
            item.get("name"): item
            for item in job_inputs.get("video_meta") or []
            if isinstance(item, dict)
        }
        names = job_inputs.get("videos") or []
        raw_catalog = edit.catalog_of(videos)
        result = []
        affected_clips: list[int] = []
        for video_index, video in enumerate(effective):
            video_id = str(video.get("id"))
            match = re.fullmatch(r"video_(\d+)", video_id)
            index = int(match.group(1)) if match else video_index
            name = names[index] if index < len(names) else video_id
            display = (meta.get(name) or {}).get("original_name") or name
            for scene in video.get("scenes") or []:
                scene_id = int(scene.get("id") or 0)
                key = (video_id, scene_id)
                original = raw_catalog[key][1]
                override = lookup.get(key) or {}
                indexes = used.get(key, [])
                affected = [
                    clip_index
                    for clip_index in indexes
                    if edit.clip_part(clips[clip_index], scene) is None
                ]
                affected_clips.extend(affected)
                start = float(scene["start_time"])
                end = float(scene["end_time"])
                result.append(
                    {
                        "video_id": video_id,
                        "scene_id": scene_id,
                        "video_name": basename(display),
                        "video_duration": float((video.get("info") or {}).get("duration") or 0.0),
                        "fps": float((video.get("info") or {}).get("fps") or 0.0),
                        "original_start": float(original["start_time"]),
                        "original_end": float(original["end_time"]),
                        "tail_trimmed": "detected_end_time" in original,
                        "start_time": start,
                        "end_time": end,
                        "status": override.get("status") or "available",
                        "parts": deepcopy(override.get("parts") or []),
                        "note": override.get("note") or "",
                        "caption": str(scene.get("caption") or ""),
                        "tags": scene_tags(scene),
                        "shot_scale": str(scene.get("shot_scale") or ""),
                        "character_score": float(scene.get("character_score") or 0.0),
                        "used": indexes,
                        "affected": bool(affected),
                        "affected_clips": affected,
                        "adjusted": bool(override),
                        "auto_excluded": bool(scene.get("interstitial") or scene.get("has_text") or scene.get("static")),
                        "thumbnail_url": (
                            f"/api/projects/{project['id']}/materials/{video_id}/{scene_id}/thumbnail"
                            f"?job_id={job['id']}&t={round((start + end) / 2, 3)}"
                        ),
                        "media_url": f"/api/projects/{project['id']}/media/{video_id}?job_id={job['id']}",
                    }
                )
        return service.clean(
            {
                "revision": project["revision"],
                "pending": edit.materials_pending(directory),
                "materials": result,
                "affected_clips": sorted(set(affected_clips)),
                "notes": load_analysis_notes(directory / "work"),
            }
        )

    def write_cuts(project: dict[str, Any], job: dict[str, Any], directory: Path, incoming: Any) -> dict[str, Any]:
        current = edit.get_cuts(directory)
        if isinstance(incoming, dict):
            service.check_revision(project, incoming.get("revision"))
        segments = edit.validate_cuts(
            incoming,
            edit.duration_of(directory),
            light_videos(directory),
            current["segments"],
        )
        current["segments"] = segments
        current["pending"] = edit.cuts_differ(segments, current.get("applied_segments") or [])
        current["conflicts"] = []
        current["revision"] = int(current.get("revision") or 1) + 1
        write_json(directory / "work" / "cut_segments.json", current)
        edit.sync_locks(directory, current, job["id"])
        return current

    @router.get("")
    def list_projects():
        with LOCK:
            service.migrate()
            projects = service.all()
            projects.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
            if len(projects) < 8:
                return {"projects": [service.public(project) for project in projects]}
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="amv-projects") as pool:
                return {"projects": list(pool.map(service.public, projects))}

    @router.post("")
    async def create_project(request: Request):
        payload = await body_of(request)
        name = clean_name(payload.get("name"))
        mode = clean_mode(payload.get("edit_mode") or "balanced")

        def run():
            with LOCK:
                project = service.new_record(name, mode)
                if "settings" in payload:
                    project["settings"] = merge_project_settings(project["settings"], payload["settings"])
                (service.directory(project["id"]) / "input").mkdir(parents=True, exist_ok=True)
                service.save(project, "create", "已建立專案")
                return service.public(project)

        return await run_in_threadpool(run)

    @router.get("/{project_id}")
    def get_project(project_id: str):
        with LOCK:
            try:
                project = service.get(project_id)
            except HTTPException:
                service.migrate()
                project = service.get(project_id)
            return service.public(project)

    @router.patch("/{project_id}")
    async def patch_project(project_id: str, request: Request):
        payload = await body_of(request)

        def run():
            with LOCK:
                unknown = set(payload) - {"name", "edit_mode", "settings", "editor_state", "revision"}
                if unknown:
                    raise HTTPException(status_code=400, detail="包含不支援的專案欄位")
                editor_only = set(payload).issubset({"editor_state", "revision"})
                project = service.mutable(project_id, payload.get("revision"), allow_busy=editor_only)
                if "name" in payload:
                    project["name"] = clean_name(payload["name"])
                if "edit_mode" in payload:
                    project["edit_mode"] = clean_mode(payload["edit_mode"])
                    editing = (project["settings"].get("params") or {}).get("editing")
                    if isinstance(editing, dict):
                        editing.pop("style", None)
                if "settings" in payload:
                    previous_render = deepcopy(service.config(project).get("render") or {})
                    project["settings"] = merge_project_settings(project["settings"], payload["settings"])
                    current_render = service.config(project).get("render") or {}
                    if previous_render != current_render and project.get("active_job_id"):
                        active = service.job(project, required=False)
                        if active is not None and service.film(active["id"]) is not None:
                            store.update(active["id"], render_pending=True)
                    editing = (project["settings"].get("params") or {}).get("editing")
                    if isinstance(editing, dict) and editing.get("style"):
                        if "edit_mode" not in payload:
                            project["edit_mode"] = clean_mode(editing["style"])
                        editing.pop("style", None)
                if "editor_state" in payload:
                    state = payload["editor_state"]
                    if not isinstance(state, dict):
                        raise HTTPException(status_code=400, detail="編輯器狀態格式無效")
                    merged = {**(project.get("editor_state") or {}), **deepcopy(state)}
                    zoom = edit.number(merged.get("zoom", 40), "縮放")
                    if zoom <= 0 or zoom > 10000:
                        raise HTTPException(status_code=400, detail="縮放超出允許範圍")
                    if not isinstance(merged.get("snapping", True), bool):
                        raise HTTPException(status_code=400, detail="吸附設定格式無效")
                    for field in ("hidden_tracks", "locked_tracks"):
                        if field in merged:
                            tracks = merged[field]
                            if not isinstance(tracks, list) or any(not isinstance(item, str) for item in tracks):
                                raise HTTPException(status_code=400, detail="軌道設定格式無效")
                    if len(json.dumps(merged, ensure_ascii=False)) > 20000:
                        raise HTTPException(status_code=400, detail="編輯器狀態過大")
                    project["editor_state"] = service.clean(merged)
                if editor_only:
                    write_json(service.directory(project_id) / "project.json", project)
                else:
                    service.save(project, "update", "已更新專案設定")
                return service.public(project)

        return await run_in_threadpool(run)

    def change_status(project_id: str, status: Any, revision: Any = None):
        with LOCK:
            project = service.get(project_id)
            service.check_revision(project, revision)
            current = service.derived_status(project)
            if status not in {"in_progress", "completed", "archived", "trashed", "restore", "review"}:
                raise HTTPException(status_code=400, detail="不支援的專案狀態")
            if status == "restore":
                if current not in READONLY:
                    raise HTTPException(status_code=409, detail="這個專案不需要還原")
                previous = project.get("previous_status") or "draft"
                project["status"] = previous
                project["status_explicit"] = bool(project.pop("previous_status_explicit", False))
                project["previous_status"] = None
            else:
                if current == "trashed":
                    if status == "trashed":
                        return service.public(project)
                    raise HTTPException(status_code=409, detail="請先從回收桶還原專案")
                if current == "archived" and status not in {"archived", "trashed"}:
                    raise HTTPException(status_code=409, detail="請先取消封存專案")
                if status in READONLY:
                    if service.busy(project):
                        raise HTTPException(status_code=409, detail="專案仍在處理中，請先取消或等待結束")
                    if current == status:
                        return service.public(project)
                    if current == "archived" and status == "trashed":
                        project["status"] = "trashed"
                    else:
                        project["previous_status"] = current
                        project["previous_status_explicit"] = bool(project.get("status_explicit"))
                        project["status"] = status
                else:
                    if service.busy(project):
                        raise HTTPException(status_code=409, detail="專案仍在處理中")
                    if status == "completed":
                        job = service.job(project, required=False)
                        if job is None or service.film(job["id"]) is None:
                            raise HTTPException(status_code=409, detail="成片尚未完成，無法標示完成")
                        if job.get("render_pending") or project.get("inputs_changed"):
                            raise HTTPException(status_code=409, detail="請先重新渲染，確認最新成片後再輸出")
                    project["status"] = status
                    project["status_explicit"] = True
            labels = {
                "in_progress": "已標示進行中",
                "completed": "已標示完成",
                "archived": "已封存專案",
                "trashed": "已移到回收桶",
                "restore": "已還原專案",
                "review": "已標示待審核",
            }
            service.save(project, status, labels[status])
            return service.public(project)

    @router.delete("/{project_id}")
    def trash_project(project_id: str, request: Request):
        revision = request.query_params.get("revision")
        value = None
        if revision is not None:
            value = edit.integer(revision, "revision")
        return change_status(project_id, "trashed", value)

    @router.post("/{project_id}/status")
    async def set_status(project_id: str, request: Request):
        payload = await body_of(request)
        return await run_in_threadpool(change_status, project_id, payload.get("status"), payload.get("revision"))

    @router.post("/{project_id}/duplicate")
    def duplicate_project(project_id: str):
        with LOCK:
            project = service.get(project_id)
            if project.get("status") == "trashed":
                raise HTTPException(status_code=409, detail="請先從回收桶還原專案")
            return service.public(service.duplicate(project))

    @router.delete("/{project_id}/permanent")
    def delete_permanent(project_id: str):
        with LOCK:
            service.permanent_delete(service.get(project_id))
            return {"ok": True}

    @router.post("/{project_id}/inputs")
    async def upload_inputs(project_id: str, request: Request):
        with LOCK:
            service.mutable(project_id)
        form = await request.form()
        staging = service.directory(project_id) / "input" / f".upload-{new_id()}"
        moved: list[Path] = []
        committed = False
        try:
            unknown = set(form.keys()) - {"videos", "audio", "lyrics", "revision"}
            if unknown:
                raise HTTPException(status_code=400, detail="包含不支援的上傳欄位")
            uploads: list[tuple[str, Any]] = []
            for kind in ("videos", "audio", "lyrics"):
                values = form.getlist(kind)
                if kind != "videos" and len(values) > 1:
                    raise HTTPException(status_code=400, detail="音樂與歌詞每次只能上傳一個檔案")
                for value in values:
                    if not isinstance(value, UploadFile):
                        raise HTTPException(status_code=400, detail="上傳欄位必須是檔案")
                    uploads.append((kind, value))
            if not uploads:
                raise HTTPException(status_code=400, detail="請選擇要上傳的檔案")
            with LOCK:
                project = service.mutable(project_id)
                count = len(project["inputs"].get("videos") or [])
            if count + sum(1 for kind, _ in uploads if kind == "videos") > settings.max_videos_per_job:
                raise HTTPException(status_code=400, detail=f"一次最多 {settings.max_videos_per_job} 部影片")

            added: dict[str, list[tuple[Path, dict[str, Any]]]] = {"videos": [], "audio": [], "lyrics": []}
            try:
                for kind, upload in uploads:
                    singular = "video" if kind == "videos" else kind
                    allowed = {"videos": VIDEO_EXTENSIONS, "audio": AUDIO_EXTENSIONS, "lyrics": LYRICS_EXTENSIONS}[kind]
                    limit = settings.max_upload_bytes
                    if kind == "lyrics":
                        limit = min(limit, 2 * 1024 * 1024)
                    path = await save_upload(
                        upload,
                        staging,
                        allowed,
                        singular,
                        limit,
                        f"{singular}_{new_id()}",
                    )
                    item: dict[str, Any] = {
                        "name": path.name,
                        "original_name": basename(upload.filename or path.name),
                        "bytes": int(path.stat().st_size),
                    }
                    if kind != "lyrics":
                        info = await run_in_threadpool(probe_media, path)
                        item["duration"] = float(info.get("duration") or 0.0)
                    else:
                        try:
                            path.read_text(encoding="utf-8-sig")
                        except UnicodeDecodeError as exc:
                            raise ValueError("lyrics file could not be verified") from exc
                    added[kind].append((path, item))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=public_upload_error(str(exc))) from exc

            revision_raw = form.get("revision", request.query_params.get("revision"))
            revision = edit.integer(revision_raw, "revision") if revision_raw not in (None, "") else None

            def commit():
                nonlocal committed
                with LOCK:
                    project = service.mutable(project_id, revision)
                    inputs = deepcopy(project["inputs"])
                    inputs["videos"] = list(inputs.get("videos") or []) + [item for _, item in added["videos"]]
                    if len(inputs["videos"]) > settings.max_videos_per_job:
                        raise HTTPException(status_code=400, detail=f"一次最多 {settings.max_videos_per_job} 部影片")
                    total = sum(int(item.get("bytes") or 0) for item in inputs["videos"])
                    if total > settings.max_job_upload_bytes:
                        raise HTTPException(status_code=400, detail="這批素材超過整份工作的大小上限")
                    obsolete = []
                    for kind in ("audio", "lyrics"):
                        if added[kind]:
                            if inputs.get(kind):
                                obsolete.append(inputs[kind])
                            inputs[kind] = added[kind][0][1]
                    destination = service.directory(project_id) / "input"
                    destination.mkdir(parents=True, exist_ok=True)
                    for values in added.values():
                        for path, item in values:
                            target = destination / item["name"]
                            replace_file(path, target)
                            moved.append(target)
                    project["inputs"] = inputs
                    if project.get("active_job_id"):
                        project["inputs_changed"] = True
                    service.save(project, "upload", "已保存上傳素材")
                    committed = True
                    remove_unreferenced(project, obsolete)
                    return service.public(project)

            return await run_in_threadpool(commit)
        finally:
            await form.close()
            if not committed:
                for path in moved:
                    path.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)

    def remove_unreferenced(project: dict[str, Any], items: list[dict[str, Any]]) -> None:
        inputs = project.get("inputs") or {}
        current = list(inputs.get("videos") or [])
        current += [inputs[kind] for kind in ("audio", "lyrics") if inputs.get(kind)]
        for item in items:
            if item.get("source_job"):
                continue
            if any(not other.get("source_job") and other.get("name") == item.get("name") for other in current):
                continue
            service.input_path(project, item).unlink(missing_ok=True)

    @router.delete("/{project_id}/inputs/{kind}/{index}")
    def delete_input(project_id: str, kind: str, index: int, request: Request):
        with LOCK:
            raw_revision = request.query_params.get("revision")
            revision = edit.integer(raw_revision, "revision") if raw_revision is not None else None
            project = service.mutable(project_id, revision)
            inputs = project["inputs"]
            if kind == "videos":
                videos = inputs.get("videos") or []
                if index < 0 or index >= len(videos):
                    raise HTTPException(status_code=404, detail="找不到專案素材")
                removed = videos.pop(index)
            elif kind in {"audio", "lyrics"}:
                if index != 0 or not inputs.get(kind):
                    raise HTTPException(status_code=404, detail="找不到專案素材")
                removed = inputs[kind]
                inputs[kind] = None
            else:
                raise HTTPException(status_code=404, detail="找不到專案素材")
            if project.get("active_job_id"):
                project["inputs_changed"] = True
            service.save(project, "remove_input", "已移除專案素材")
            remove_unreferenced(project, [removed])
            return service.public(project)

    @router.post("/{project_id}/start")
    async def start_project(project_id: str, request: Request):
        payload = await body_of(request, optional=True)

        def run():
            with LOCK:
                project = service.mutable(project_id, payload.get("revision"))
                return service.public(service.start(project, str(payload.get("mode") or "direct")))

        return await run_in_threadpool(run)

    @router.post("/{project_id}/cancel")
    def cancel_project(project_id: str):
        with LOCK:
            project = service.mutable(project_id, allow_busy=True)
            cancelled = []
            for job in service.jobs(project):
                if job.get("status") in ACTIVE:
                    service.worker.cancel(job["id"])
                    cancelled.append(job["id"])
            if cancelled:
                service.save(project, "cancel", "已要求取消工作", cancelled[-1])
            return service.public(project)

    @router.post("/{project_id}/jobs/{job_id}/activate")
    def activate_job(project_id: str, job_id: str):
        with LOCK:
            project = service.mutable(project_id)
            service.job(project, job_id)
            project["active_job_id"] = job_id
            project["status_explicit"] = False
            service.save(project, "activate", "已切換工作版本", job_id)
            return service.public(project)

    @router.get("/{project_id}/history")
    def get_history(project_id: str):
        with LOCK:
            return {"history": service.public(service.get(project_id))["history"]}

    @router.get("/{project_id}/cuts")
    def get_cuts(project_id: str, request: Request):
        with LOCK:
            project, job, directory = context(project_id, request)
            persist = project.get("status") not in READONLY and job.get("status") not in ACTIVE
            if job.get("status") in ACTIVE and not (directory / "work" / "cut_segments.json").exists():
                raise HTTPException(status_code=409, detail="工作仍在處理中")
            cuts = edit.get_cuts(directory, persist=persist)
            return cuts_response(project, directory, cuts)

    @router.put("/{project_id}/cuts")
    async def put_cuts(project_id: str, request: Request):
        payload = await body_of(request)

        def run():
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                with transaction(files_for(project, directory, job)):
                    cuts = write_cuts(project, job, directory, payload)
                    if cuts.get("pending"):
                        store.update(job["id"], render_pending=True)
                    service.save(project, "cuts", "已保存畫面切點", job["id"])
                return cuts_response(project, directory, cuts)

        return await run_in_threadpool(run)

    @router.post("/{project_id}/cuts/reset")
    async def reset_cuts(project_id: str, request: Request):
        payload = await body_of(request, optional=True)

        def run():
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                keep = payload.get("keep_manual", False)
                if not isinstance(keep, bool):
                    raise HTTPException(status_code=400, detail="keep_manual 必須是布林值")
                with transaction(files_for(project, directory)):
                    cuts = edit.get_cuts(directory)
                    cuts["segments"] = edit.reset_cuts(
                        directory,
                        cuts,
                        review.load_rhythm(directory),
                        service.config(project, job),
                        keep,
                    )
                    cuts["pending"] = edit.cuts_differ(cuts["segments"], cuts.get("applied_segments") or [])
                    cuts["conflicts"] = []
                    cuts["revision"] = int(cuts.get("revision") or 1) + 1
                    write_json(directory / "work" / "cut_segments.json", cuts)
                    edit.sync_locks(directory, cuts, job["id"])
                    service.save(project, "reset_cuts", "已依拍點重新產生畫面切點", job["id"])
                return cuts_response(project, directory, cuts)

        return await run_in_threadpool(run)

    @router.get("/{project_id}/materials")
    def get_materials(project_id: str, request: Request):
        with LOCK:
            project, job, directory = context(project_id, request)
            return materials_response(project, job, directory)

    @router.put("/{project_id}/materials")
    async def put_materials(project_id: str, request: Request):
        payload = await body_of(request)

        def run():
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                with transaction(files_for(project, directory, job)):
                    edit.get_cuts(directory)
                    edit.save_materials(directory, job["id"], payload.get("materials"))
                    if edit.materials_pending(directory):
                        store.update(job["id"], render_pending=True)
                    service.save(project, "materials", "已保存素材調整", job["id"])
                return materials_response(project, job, directory)

        return await run_in_threadpool(run)

    def queue_render(project: dict[str, Any], job: dict[str, Any], directory: Path) -> dict[str, Any]:
        service.ensure_subtitles_idle(project)
        service.capacity()
        plan = review.load_plan(directory)
        from auto_amv.pipeline.edit_schema import validate_edit

        videos = apply_scene_overrides(review.load_raw_videos(directory), edit.applied_materials(directory))
        from auto_amv.pipeline.draft_edit import save_resolved, validation_conflict

        save_resolved(directory, service.config(project, job))
        plan = review.load_plan(directory)
        try:
            validate_edit(plan, videos, edit.duration_of(directory))
        except ValueError as exc:
            raise validation_conflict(exc, plan) from exc
        job = service.refresh_job_settings(project, job)
        inputs = dict(job.get("inputs") or {})
        inputs["review_render"] = True
        (directory / "cancel.requested").unlink(missing_ok=True)
        updated = store.update(
            job["id"],
            status="queued",
            progress=0,
            message="審核重渲染已排隊",
            error=None,
            inputs=inputs,
            cancelled=False,
            cancel_requested=False,
        )
        project["status"] = "in_progress"
        project["status_explicit"] = False
        return updated

    def catch_up_lyrics(project_id: str, payload: dict[str, Any], request: Request) -> None:
        """Encode edited lyrics before replanning, without holding the lock during inference."""
        from auto_amv.pipeline import embeddings

        try:
            with LOCK:
                _, job, directory = editable_context(project_id, payload, request)
                work = directory / "work"
                if not (work / embeddings.FOLDER).is_dir():
                    return
                lyrics = review.load_lyrics(directory)
                if not embeddings.lyrics_pending(work, lyrics):
                    return
                videos = review.load_raw_videos(directory)
            config, _ = service.worker._job_config(job)
        except Exception:
            return  # The locked section reports the actual problem.
        embeddings.catch_up_lyrics(work, videos, lyrics, config, download=False)

    @router.post("/{project_id}/replan")
    async def replan(project_id: str, request: Request):
        payload = await body_of(request, optional=True)

        def run():
            catch_up_lyrics(project_id, payload, request)
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                mode = payload.get("mode") or "cuts"
                render = payload.get("render", False)
                if mode not in {"cuts", "materials"}:
                    raise HTTPException(status_code=400, detail="不支援的重新編排模式")
                if not isinstance(render, bool):
                    raise HTTPException(status_code=400, detail="render 必須是布林值")
                if render:
                    service.capacity()
                cuts = edit.get_cuts(directory, persist=False)
                try:
                    plan = edit.plan_fixed(directory, cuts, service.config(project, job), mode=mode)
                except edit.EditConflict as exc:
                    cuts["conflicts"] = exc.conflicts
                    write_json(directory / "work" / "cut_segments.json", cuts)
                    raise
                with transaction(files_for(project, directory, job)):
                    review.clear_review_backup(directory)
                    cuts = edit.commit_plan(directory, job["id"], cuts, plan)
                    store.update(job["id"], render_pending=True)
                    if render:
                        queue_render(project, store.get(job["id"]), directory)
                    service.save(
                        project,
                        "replan",
                        "已依畫面切點重新編排" if mode == "cuts" else "已套用素材調整並重新編排",
                        job["id"],
                    )
                if render:
                    service.worker.submit(job["id"])
                return {
                    "ok": True,
                    "cuts": cuts_response(project, directory, cuts),
                    "job": service.public_job(project, store.get(job["id"])),
                }

        return await run_in_threadpool(run)

    @router.get("/{project_id}/output-settings")
    def get_output_settings(project_id: str):
        from auto_amv.pipeline.render_profile import normalize_render

        with LOCK:
            project = service.get(project_id)
            job = service.job(project, required=False)
            config = service.config(project, job)
            render = config.get("render") or {}
            result = {
                **normalize_render(render),
                "fit_mode": render.get("fit_mode") or "pad",
                "video_bitrate": int(render.get("video_bitrate") or 0),
                "audio_bitrate": int(render.get("audio_bitrate") or 0),
                "burn_subtitles": render.get("subtitle_output") == "burn" if render.get("subtitle_output") else bool(render.get("burn_subtitles", False)),
                "subtitle_output": render.get("subtitle_output") or ("burn" if render.get("burn_subtitles", False) else "none"),
                "subtitle_size": int(render.get("subtitle_size", 56)),
                "subtitle_margin": int(render.get("subtitle_margin", 48)),
                "end_card_sec": float(render.get("end_card_sec", 0.0)),
                "end_card_text": str(render.get("end_card_text") or "自動剪歌姬"),
            }
            return {"render": result, "revision": project["revision"]}

    @router.post("/{project_id}/render")
    async def render_project(project_id: str, request: Request):
        payload = await body_of(request, optional=True)

        def run():
            if payload.get("apply_pending"):
                catch_up_lyrics(project_id, payload, request)
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                cuts = edit.get_cuts(directory, persist=False)
                materials_pending = edit.materials_pending(directory)
                pending = bool(cuts.get("pending") or materials_pending)
                if pending and not payload.get("apply_pending"):
                    raise HTTPException(status_code=409, detail="還有未套用的調整，請先重新編排")
                clips = payload.get("clips") or []
                if not isinstance(clips, list) or any(not isinstance(item, dict) for item in clips):
                    raise HTTPException(status_code=400, detail="剪輯修改格式無效")
                with transaction(files_for(project, directory, job)):
                    if "render" in payload:
                        if not isinstance(payload["render"], dict):
                            raise HTTPException(status_code=400, detail="輸出設定格式無效")
                        project["settings"] = merge_project_settings(
                            project["settings"], {"params": {"render": payload["render"]}}
                        )
                    review.clear_review_backup(directory)
                    if clips:
                        from auto_amv.pipeline.draft_edit import apply_draft_edits

                        original = review.load_plan(directory)
                        updated = apply_draft_edits(
                            original,
                            review.load_videos(directory),
                            review.load_rhythm(directory),
                            clips,
                            locked=review.locked_indexes(directory),
                            raw_videos=review.load_raw_videos(directory),
                        )
                        write_json(directory / "work" / "edit_decision.json", updated)
                    if pending:
                        plan = edit.plan_fixed(
                            directory,
                            cuts,
                            service.config(project, job),
                            mode="materials" if materials_pending else "cuts",
                        )
                        edit.commit_plan(directory, job["id"], cuts, plan)
                    review.clear_review_backup(directory)
                    store.update(job["id"], render_pending=True)
                    job = store.get(job["id"])
                    queue_render(project, job, directory)
                    service.save(project, "render", "依目前剪輯重新剪切並渲染", job["id"])
                service.worker.submit(job["id"])
                return service.public(project)

        return await run_in_threadpool(run)

    @router.put("/{project_id}/edits")
    async def save_edits(project_id: str, request: Request):
        payload = await body_of(request)

        def run():
            with LOCK:
                project, job, directory = editable_context(project_id, payload, request)
                unknown = set(payload) - {"cuts", "beats", "sections", "lyrics", "marks", "materials", "clips", "revision", "job_id"}
                if unknown:
                    raise HTTPException(status_code=400, detail="包含不支援的編輯欄位")
                job_id = job["id"]

                def wrapped(name: str) -> dict[str, Any]:
                    value = payload[name]
                    if isinstance(value, list) and name != "beats":
                        return {"clips" if name == "marks" else name: value}
                    if not isinstance(value, dict):
                        raise HTTPException(status_code=400, detail=f"{name} 格式無效")
                    return value

                try:
                    with transaction(files_for(project, directory, job)):
                        if (directory / "work" / "rhythm.json").exists():
                            edit.get_cuts(directory)
                        if payload.get("beats") is not None:
                            review.save_review_beats(directory, job_id, wrapped("beats"))
                        if payload.get("sections") is not None:
                            review.save_review_sections(directory, job_id, wrapped("sections"))
                        if payload.get("lyrics") is not None:
                            review.save_review_lyrics(directory, job_id, wrapped("lyrics"))
                        if payload.get("materials") is not None:
                            edit.save_materials(directory, job_id, payload["materials"])
                        if payload.get("cuts") is not None:
                            write_cuts(project, job, directory, payload["cuts"])
                        if payload.get("clips") is not None:
                            clip_edits = payload["clips"]
                            if isinstance(clip_edits, dict):
                                clip_edits = clip_edits.get("clips")
                            if not isinstance(clip_edits, list) or any(not isinstance(item, dict) for item in clip_edits):
                                raise HTTPException(status_code=400, detail="剪輯修改格式無效")
                            if clip_edits:
                                original = review.load_plan(directory)
                                locked = review.locked_indexes(directory)
                                if payload.get("marks") is not None:
                                    mark_items = wrapped("marks").get("clips") or []
                                    locked = {
                                        int(item.get("index") or 0)
                                        for item in mark_items
                                        if isinstance(item, dict) and item.get("locked")
                                    }
                                from auto_amv.pipeline.draft_edit import apply_draft_edits

                                updated = apply_draft_edits(
                                    original,
                                    review.load_videos(directory),
                                    review.load_rhythm(directory),
                                    clip_edits,
                                    locked=locked,
                                    raw_videos=review.load_raw_videos(directory),
                                )
                                review.clear_review_backup(directory)
                                write_json(directory / "work" / "edit_decision.json", updated)
                                store.update(job_id, render_pending=True)

                        if payload.get("marks") is not None:
                            plan = review.load_plan(directory)
                            review.save_review_marks(directory, job_id, wrapped("marks"), len(plan.get("clips") or []))
                        if any(
                            payload.get(key) is not None
                            for key in ("cuts", "beats", "sections", "lyrics", "materials", "clips")
                        ):
                            store.update(job_id, render_pending=True)
                        service.save(project, "edits", "已保存專案編輯", job_id)
                except (TypeError, ValueError) as exc:
                    if isinstance(exc, (edit.EditConflict, review.ReviewError, PathSandboxError)):
                        raise
                    raise HTTPException(status_code=400, detail="編輯內容格式無效") from exc
                result: dict[str, Any] = {"ok": True, "revision": project["revision"]}
                cuts = read_json(directory / "work" / "cut_segments.json")
                if isinstance(cuts, dict):
                    result["cuts"] = cuts_response(project, directory, cuts)
                return result

        return await run_in_threadpool(run)

    def source_media(project: dict[str, Any], video: str, requested: Optional[str] = None) -> tuple[Path, Optional[dict[str, Any]]]:
        job = service.job(project, requested, required=False)
        if job is not None:
            inputs = job.get("inputs") or {}
            root = store.directory(job["id"]) / "input"
            if video == "audio":
                name = inputs.get("audio")
            else:
                index = video_index(video)
                names = inputs.get("videos") or []
                name = names[index] if 0 <= index < len(names) else None
            if not name:
                raise HTTPException(status_code=404, detail="找不到這個專案的來源影片")
            path = safe_file(root, name)
        else:
            inputs = project.get("inputs") or {}
            if video == "audio":
                item = inputs.get("audio")
            else:
                index = video_index(video)
                videos = inputs.get("videos") or []
                item = videos[index] if 0 <= index < len(videos) else None
            if not item:
                raise HTTPException(status_code=404, detail="找不到這個專案的來源影片")
            path = service.input_path(project, item)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="找不到這個專案的來源檔案")
        return path, job

    def video_index(video: str) -> int:
        match = re.fullmatch(r"(?:video_)?(\d{1,4})", video)
        if not match:
            raise HTTPException(status_code=404, detail="找不到這個專案的來源影片")
        return int(match.group(1))

    def thumbnail(source: Path, cache_dir: Path, stamp: float) -> FileResponse:
        stat = source.stat()
        digest = hashlib.sha256(
            f"{source.name}:{stat.st_size}:{stat.st_mtime_ns}:{stamp:.3f}".encode("utf-8")
        ).hexdigest()[:24]
        target = cache_dir / f"{digest}.jpg"
        lock = _CACHE_LOCKS[int(digest[:4], 16) % len(_CACHE_LOCKS)]
        with lock:
            if not target.is_file():
                cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = cache_dir / f".{digest}.{new_id()}.jpg"
                try:
                    with _MEDIA_LIMIT:
                        completed = run_tool(
                            [
                                "ffmpeg", "-y", "-v", "error",
                                "-ss", f"{max(0.0, stamp):.3f}",
                                "-i", str(source),
                                "-frames:v", "1",
                                "-vf", "scale=320:-2",
                                "-q:v", "4",
                                str(temporary),
                            ],
                            capture_output=True,
                            timeout=30,
                            check=False,
                        )
                    if completed.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
                        raise HTTPException(status_code=422, detail="無法產生縮圖")
                    replace_file(temporary, target)
                except subprocess.TimeoutExpired as exc:
                    raise HTTPException(status_code=422, detail="產生縮圖逾時") from exc
                finally:
                    temporary.unlink(missing_ok=True)
        return FileResponse(target, media_type="image/jpeg")

    @router.get("/{project_id}/materials/{video}/{scene}/thumbnail")
    def get_thumbnail(project_id: str, video: str, scene: int, request: Request):
        project = service.get(project_id)
        source, job = source_media(project, video, request.query_params.get("job_id"))
        if job is None or video == "audio":
            raise HTTPException(status_code=404, detail="找不到這個來源鏡頭")
        directory = store.directory(job["id"])
        video_id = f"video_{video_index(video):02d}"
        found = None
        for item in light_videos(directory):
            if str(item.get("id")) == video_id:
                found = next((entry for entry in item["scenes"] if int(entry.get("id") or 0) == scene), None)
                break
        if found is None:
            raise HTTPException(status_code=404, detail="找不到這個來源鏡頭")
        override = next(
            (
                item
                for item in load_scene_overrides(directory / "work")
                if edit.key_of(item) == (video_id, scene)
            ),
            None,
        )
        chosen = override or found
        stamp = (float(chosen["start_time"]) + float(chosen["end_time"])) / 2
        requested_time = request.query_params.get("time")
        if requested_time is None:
            requested_time = request.query_params.get("t")
        if requested_time is not None:
            stamp = edit.number(requested_time)
            if stamp < 0 or stamp > float(
                next(
                    (item.get("info") or {}).get("duration") or 0
                    for item in light_videos(directory)
                    if str(item.get("id")) == video_id
                )
            ):
                raise HTTPException(status_code=400, detail="縮圖時間超出影片範圍")
        return thumbnail(source, directory / "work" / "thumbnails", stamp)

    @router.get("/{project_id}/cover")
    def get_cover(project_id: str, request: Request):
        project = service.get(project_id)
        requested = request.query_params.get("job_id")
        job = service.job(project, requested, required=False)
        if job is not None:
            directory = store.directory(job["id"])
            plan = read_json(directory / "work" / "edit_decision.json", {}) or {}
            clips = plan.get("clips") or []
            if clips:
                clip = clips[0]
                source, _ = source_media(project, str(clip["video_id"]), job["id"])
                stamp = float(clip.get("source_start") or 0.0) + float(clip.get("source_duration") or 0.0) / 2
                return thumbnail(source, directory / "work" / "thumbnails", stamp)
            videos = light_videos(directory)
            if videos and videos[0].get("scenes"):
                scene = videos[0]["scenes"][0]
                source, _ = source_media(project, str(videos[0]["id"]), job["id"])
                stamp = (float(scene["start_time"]) + float(scene["end_time"])) / 2
                return thumbnail(source, directory / "work" / "thumbnails", stamp)
        source, job = source_media(project, "video_00", requested)
        cache = (
            store.directory(job["id"]) / "work" / "thumbnails"
            if job is not None
            else service.directory(project_id) / "cache"
        )
        return thumbnail(source, cache, 0.0)

    @router.get("/{project_id}/media/{video}")
    def get_media(project_id: str, video: str, request: Request):
        project = service.get(project_id)
        source, _ = source_media(project, video, request.query_params.get("job_id"))
        mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        return FileResponse(source, media_type=mime)

    @router.get("/{project_id}/film")
    def get_film(project_id: str, request: Request):
        project = service.get(project_id)
        job = service.job(project, request.query_params.get("job_id"))
        path = service.film(job["id"])
        if path is None:
            raise HTTPException(status_code=404, detail="找不到成片")
        return FileResponse(path, media_type=film_mime(path))

    @router.get("/{project_id}/waveform")
    def get_waveform(project_id: str, request: Request):
        project = service.get(project_id)
        source, job = source_media(project, "audio", request.query_params.get("job_id"))
        cache_dir = (
            store.directory(job["id"]) / "work"
            if job is not None
            else service.directory(project_id) / "cache"
        )
        stat = source.stat()
        digest = hashlib.sha256(f"{source.name}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:24]
        cache = cache_dir / "waveform.json"
        lock = _CACHE_LOCKS[int(digest[:4], 16) % len(_CACHE_LOCKS)]
        with lock:
            cached = read_json(cache)
            if isinstance(cached, dict) and cached.get("key") == digest:
                return {"duration": cached["duration"], "peaks": cached["peaks"]}
            try:
                with _MEDIA_LIMIT:
                    completed = run_tool(
                        [
                            "ffmpeg", "-v", "error", "-i", str(source),
                            "-vn", "-ac", "1", "-ar", "4000",
                            "-f", "s16le", "pipe:1",
                        ],
                        capture_output=True,
                        timeout=120,
                        check=False,
                    )
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(status_code=422, detail="產生波形逾時") from exc
            if completed.returncode != 0:
                raise HTTPException(status_code=422, detail="無法產生音樂波形")
            import numpy as np

            samples = np.frombuffer(completed.stdout[: len(completed.stdout) // 2 * 2], dtype="<i2")
            duration = float(len(samples)) / 4000.0
            if job is not None:
                rhythm = read_json(store.directory(job["id"]) / "work" / "rhythm.json", {}) or {}
                duration = float(rhythm.get("duration") or duration)
            count = min(1200, max(1, len(samples)))
            peaks: list[float] = []
            if len(samples):
                absolute = np.abs(samples.astype(np.int32))
                bounds = np.linspace(0, len(samples), count + 1, dtype=int)
                values = [
                    int(absolute[bounds[index]:bounds[index + 1]].max(initial=0))
                    for index in range(count)
                ]
                maximum = max(values) or 1
                peaks = [round(value / maximum, 4) for value in values]
            write_json(cache, {"key": digest, "duration": duration, "peaks": peaks})
            return {"duration": duration, "peaks": peaks}

    from auto_amv.api.subtitles import create_subtitle_router

    router.include_router(create_subtitle_router(service), prefix="")
    return router
