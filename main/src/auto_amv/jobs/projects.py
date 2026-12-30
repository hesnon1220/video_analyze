from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from auto_amv.core.exports import export_dir, film_path
from auto_amv.core.paths import PathSandboxError, ensure_within, job_dir, new_id
from auto_amv.core.project_io import LOCK, link_file, now, public_data, read_json, safe_file, write_json
from auto_amv.core.project_settings import (
    build_project_config,
    default_project_settings,
    new_project_settings,
    snapshot_config,
)
from auto_amv.pipeline.styles import refine_style_from_song

logger = logging.getLogger(__name__)
ACTIVE = {"uploading", "queued", "running"}
READONLY = {"archived", "trashed"}

_scene_cache: OrderedDict[str, tuple[tuple[int, int], list[dict[str, Any]]]] = OrderedDict()
_scene_cache_lock = threading.Lock()


def light_videos(directory: Path) -> list[dict[str, Any]]:
    path = directory / "work" / "scenes.json"
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    signature = (stat.st_mtime_ns, stat.st_size)
    key = str(path)
    with _scene_cache_lock:
        cached = _scene_cache.get(key)
        if cached and cached[0] == signature:
            _scene_cache.move_to_end(key)
            return cached[1]
    raw = read_json(path, []) or []
    result = []
    fields = (
        "id", "start_time", "end_time", "duration", "detected_end_time", "caption", "shot_scale",
        "character_score", "interstitial", "has_text", "static", "mood", "tags",
    )
    if isinstance(raw, list):
        for video in raw:
            if not isinstance(video, dict):
                continue
            info = video.get("info") or {}
            result.append(
                {
                    "id": video.get("id"),
                    "info": {"duration": info.get("duration") or 0, "fps": info.get("fps") or 0},
                    "scenes": [
                        {field: scene[field] for field in fields if field in scene}
                        for scene in video.get("scenes") or []
                        if isinstance(scene, dict)
                    ],
                }
            )
    with _scene_cache_lock:
        _scene_cache[key] = (signature, result)
        _scene_cache.move_to_end(key)
        while len(_scene_cache) > 8:
            _scene_cache.popitem(last=False)
    return result


def basename(value: Any) -> str:
    return str(value or "").replace("\\", "/").split("/")[-1]


class ProjectService:
    def __init__(self, settings: Any, store: Any, worker: Any):
        self.settings = settings
        self.store = store
        self.worker = worker
        self.root = settings.output_dir / "projects"
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, project_id: str) -> Path:
        try:
            return job_dir(self.root, project_id)
        except PathSandboxError as exc:
            raise HTTPException(status_code=404, detail="找不到專案") from exc

    def get(self, project_id: str) -> dict[str, Any]:
        path = self.directory(project_id) / "project.json"
        project = read_json(path)
        if not isinstance(project, dict) or project.get("id") != project_id:
            raise HTTPException(status_code=404, detail="找不到專案")
        return project

    def all(self) -> list[dict[str, Any]]:
        result = []
        for path in self.root.glob("*/project.json"):
            project = read_json(path)
            if isinstance(project, dict) and project.get("id") == path.parent.name:
                result.append(project)
        return result

    def save(
        self,
        project: dict[str, Any],
        action: Optional[str] = None,
        message: str = "",
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        project["revision"] = int(project.get("revision") or 0) + 1
        project["updated_at"] = now()
        if action:
            history = list(project.get("history") or [])
            history.append(
                {
                    "at": project["updated_at"],
                    "action": action,
                    "message": message,
                    "job_id": job_id if job_id is not None else project.get("active_job_id"),
                }
            )
            project["history"] = history[-300:]
        write_json(self.directory(project["id"]) / "project.json", project)
        return project

    def check_revision(self, project: dict[str, Any], revision: Any) -> None:
        if revision is None:
            return
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise HTTPException(status_code=400, detail="revision 格式無效")
        if revision != int(project.get("revision") or 1):
            raise HTTPException(status_code=409, detail="專案已被其他操作更新，請重新載入")

    def jobs(self, project: dict[str, Any]) -> list[dict[str, Any]]:
        result = []
        for job_id in project.get("job_ids") or []:
            try:
                job = self.store.get(job_id)
            except (FileNotFoundError, PathSandboxError, json.JSONDecodeError):
                continue
            if job.get("project_id") and job["project_id"] != project["id"]:
                continue
            result.append(job)
        return result

    def job(self, project: dict[str, Any], requested: Optional[str] = None, required: bool = True) -> Optional[dict[str, Any]]:
        job_id = requested or project.get("active_job_id")
        if not job_id:
            if required:
                raise HTTPException(status_code=409, detail="專案尚未開始處理")
            return None
        if job_id not in (project.get("job_ids") or []):
            raise HTTPException(status_code=404, detail="找不到這個專案的工作")
        try:
            job = self.store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到這個專案的工作") from exc
        if job.get("project_id") and job["project_id"] != project["id"]:
            raise HTTPException(status_code=404, detail="找不到這個專案的工作")
        return job

    def busy(self, project: dict[str, Any]) -> bool:
        return any(job.get("status") in ACTIVE for job in self.jobs(project))

    def ensure_subtitles_idle(self, project: dict[str, Any]) -> None:
        from auto_amv.api.subtitles import generating

        for job_id in project.get("job_ids") or []:
            if generating(self.store.directory(job_id)):
                raise HTTPException(status_code=409, detail="字幕正在處理中，請等待完成或取消字幕處理")

    def mutable(
        self,
        project_id: str,
        revision: Any = None,
        allow_busy: bool = False,
    ) -> dict[str, Any]:
        project = self.get(project_id)
        if project.get("status") in READONLY:
            raise HTTPException(status_code=409, detail="專案已封存或移到回收桶，請先還原")
        if not allow_busy and self.busy(project):
            raise HTTPException(status_code=409, detail="專案仍在處理中，請先取消或等待結束")
        self.check_revision(project, revision)
        return project

    def input_path(self, project: dict[str, Any], item: dict[str, Any]) -> Path:
        try:
            source_job = item.get("source_job")
            if source_job:
                self.job(project, str(source_job))
                root = self.store.directory(str(source_job)) / "input"
            else:
                root = self.directory(project["id"]) / "input"
            return safe_file(root, item.get("name"))
        except PathSandboxError as exc:
            raise HTTPException(status_code=404, detail="找不到專案素材") from exc

    def legacy_inputs(self, job: dict[str, Any]) -> dict[str, Any]:
        inputs = job.get("inputs") or {}
        directory = self.store.directory(job["id"]) / "input"
        meta = {
            str(item.get("name")): item
            for item in inputs.get("video_meta") or []
            if isinstance(item, dict)
        }

        def convert(name: Any, kind: str) -> Optional[dict[str, Any]]:
            if not name:
                return None
            try:
                path = safe_file(directory, str(name))
            except PathSandboxError:
                return None
            info = meta.get(str(name)) or {}
            size = info.get("bytes")
            if size is None:
                size = path.stat().st_size if path.is_file() else 0
            item: dict[str, Any] = {
                "name": str(name),
                "original_name": basename(info.get("original_name") or name),
                "bytes": int(size or 0),
                "source_job": job["id"],
            }
            if kind != "lyrics":
                duration = info.get("duration")
                if kind == "audio" and duration is None:
                    duration = (job.get("result") or {}).get("duration")
                item["duration"] = float(duration or 0.0)
            return item

        videos = [convert(name, "video") for name in inputs.get("videos") or []]
        return {
            "videos": [item for item in videos if item is not None],
            "audio": convert(inputs.get("audio"), "audio"),
            "lyrics": convert(inputs.get("lyrics"), "lyrics"),
        }

    def new_record(self, name: str, edit_mode: str, project_id: Optional[str] = None) -> dict[str, Any]:
        snapshot = snapshot_config(self.settings)
        stamp = now()
        return {
            "schema_version": 1,
            "id": project_id or new_id(),
            "name": name,
            "status": "draft",
            "status_explicit": False,
            "previous_status": None,
            "edit_mode": edit_mode,
            "active_job_id": None,
            "job_ids": [],
            "inputs": {"videos": [], "audio": None, "lyrics": None},
            "settings": new_project_settings(snapshot),
            "pipeline_snapshot": snapshot,
            "editor_state": {"zoom": 40, "snapping": True, "hidden_tracks": []},
            "revision": 0,
            "created_at": stamp,
            "updated_at": stamp,
            "history": [],
            "exports": [],
        }

    def migrate(self) -> int:
        created = 0
        with LOCK:
            projects = self.all()
            registered = {job_id for project in projects for job_id in project.get("job_ids") or []}
            project_ids = {project["id"] for project in projects}
            shared_snapshot = None
            for path in sorted(self.settings.jobs_dir.glob("*/job.json")):
                job_id = path.parent.name
                if job_id in registered or not re.fullmatch(r"[a-f0-9]{32}", job_id):
                    continue
                job = read_json(path)
                if not isinstance(job, dict) or job.get("id") != job_id:
                    continue
                owner = job.get("project_id")
                if owner:
                    # Recover an interrupted association without creating a duplicate project.
                    if owner in project_ids:
                        project = self.get(owner)
                        project["job_ids"] = list(project.get("job_ids") or []) + [job_id]
                        if not project.get("active_job_id"):
                            project["active_job_id"] = job_id
                        self.save(project)
                        registered.add(job_id)
                    continue
                if shared_snapshot is None:
                    shared_snapshot = snapshot_config(self.settings)
                inputs = job.get("inputs") or {}
                project_id = job_id if not self.directory(job_id).exists() else new_id()
                audio_name = basename(inputs.get("audio"))
                created_at = job.get("created_at") or now()
                if audio_name and Path(audio_name).stem != "audio":
                    name = Path(audio_name).stem
                else:
                    name = f"專案 {str(created_at)[:10]}"
                status = job.get("status")
                project_status = (
                    "review" if status == "succeeded"
                    else "failed" if status == "failed"
                    else "in_progress"
                )
                project = {
                    "schema_version": 1,
                    "id": project_id,
                    "name": name,
                    "status": project_status,
                    "status_explicit": False,
                    "previous_status": None,
                    "edit_mode": inputs.get("style") or "balanced",
                    "active_job_id": job_id,
                    "job_ids": [job_id],
                    "inputs": self.legacy_inputs(job),
                    "settings": {
                        "beats_per_cut": int(inputs.get("beats_per_cut") or 0),
                        "use_character": bool(inputs.get("use_character", True)),
                        "use_vocals": bool(inputs.get("use_vocals", False)),
                        "params": deepcopy(inputs.get("params") or {}),
                    },
                    "pipeline_snapshot": deepcopy(shared_snapshot),
                    "editor_state": {"zoom": 40, "snapping": True, "hidden_tracks": []},
                    "revision": 1,
                    "created_at": created_at,
                    "updated_at": job.get("updated_at") or created_at,
                    "legacy": True,
                    "exports": [job_id],
                    "history": [
                        {
                            "at": now(),
                            "action": "migrate",
                            "message": "已從既有工作建立專案",
                            "job_id": job_id,
                        }
                    ],
                }
                write_json(self.directory(project_id) / "project.json", project)
                registered.add(job_id)
                created += 1
        return created

    def derived_status(self, project: dict[str, Any]) -> str:
        stored = project.get("status") or "draft"
        if stored in READONLY:
            return stored
        job = None
        if project.get("active_job_id"):
            try:
                job = self.job(project, required=False)
            except HTTPException:
                job = None
        if self.busy(project):
            return "in_progress"
        if project.get("status_explicit"):
            return stored
        if job is None:
            return stored if stored in {"in_progress", "review", "completed"} else "draft"
        status = job.get("status")
        if status == "failed":
            return "failed"
        if job.get("cancelled") or status == "cancelled":
            directory = self.store.directory(job["id"])
            return "review" if (directory / "work" / "scenes.json").exists() else "in_progress"
        if job.get("error"):
            return "failed"
        if status == "succeeded":
            return "review"
        return stored

    def public_job(self, project: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        result = deepcopy(job)
        result["project_id"] = project["id"]
        return self.clean(result)

    def clean(self, value: Any) -> Any:
        bases = [self.settings.root, self.settings.userdata_dir, self.settings.models_root]
        roots = tuple(form for base in bases if base for form in (str(base), str(base).replace("\\", "/")))
        return public_data(value, roots)

    def film(self, job_id: str) -> Optional[Path]:
        path = film_path(self.store.directory(job_id), export_dir(self.settings.exports_dir, job_id))
        return path if path.is_file() else None

    def public(self, project: dict[str, Any]) -> dict[str, Any]:
        jobs = self.jobs(project)
        active = next((job for job in jobs if job["id"] == project.get("active_job_id")), None)
        has_materials = has_plan = has_film = False
        film_job_id = None
        cover = None
        if active:
            directory = self.store.directory(active["id"])
            work = directory / "work"
            has_plan = (work / "edit_decision.json").is_file()
            has_materials = (work / "scenes.json").is_file() and (
                has_plan
                or bool(active.get("analysis_completed"))
                or active.get("status") == "succeeded"
            )
            has_film = self.film(active["id"]) is not None
            if has_film:
                film_job_id = active["id"]
        if not has_film:
            for job in reversed(jobs):
                if self.film(job["id"]) is not None:
                    film_job_id = job["id"]
                    break
        if has_materials:
            cover = f"/api/projects/{project['id']}/cover?job_id={active['id']}"
        elif (project.get("inputs") or {}).get("videos"):
            cover = f"/api/projects/{project['id']}/cover"

        def clean_input(item: Optional[dict[str, Any]], kind: str) -> Optional[dict[str, Any]]:
            if not item:
                return None
            result = {
                "name": basename(item.get("name")),
                "original_name": basename(item.get("original_name") or item.get("name")),
                "bytes": int(item.get("bytes") or 0),
            }
            if kind != "lyrics":
                result["duration"] = float(item.get("duration") or 0.0)
            return result

        inputs = project.get("inputs") or {}
        history = list(deepcopy(project.get("history") or []))
        for job in jobs:
            status = job.get("status")
            if status in {"succeeded", "failed", "cancelled"}:
                if job.get("cancelled") or status == "cancelled":
                    action = "cancelled"
                elif status == "failed" or job.get("error"):
                    action = "failed"
                elif job.get("analysis_only"):
                    action = "analyzed"
                else:
                    action = "succeeded"
                history.append(
                    {
                        "at": job.get("updated_at") or job.get("created_at") or "",
                        "action": action,
                        "message": job.get("message") or "",
                        "job_id": job["id"],
                    }
                )
        history.sort(key=lambda item: str(item.get("at") or ""))
        result = {
            key: deepcopy(project.get(key))
            for key in (
                "schema_version", "id", "name", "previous_status", "edit_mode",
                "active_job_id", "job_ids", "settings", "editor_state", "revision",
                "created_at", "updated_at",
            )
        }
        result.update(
            {
                "status": self.derived_status(project),
                "inputs": {
                    "videos": [clean_input(item, "video") for item in inputs.get("videos") or []],
                    "audio": clean_input(inputs.get("audio"), "audio"),
                    "lyrics": clean_input(inputs.get("lyrics"), "lyrics"),
                },
                "job": self.public_job(project, active) if active else None,
                "jobs": [self.public_job(project, job) for job in reversed(jobs)],
                "has_materials": has_materials,
                "has_plan": has_plan,
                "has_film": has_film,
                "film_job_id": film_job_id,
                "cover_url": cover,
                "history": self.clean(history),
                "analysis_only": bool(active and active.get("analysis_only")),
                "render_pending": bool(active and active.get("render_pending")),
                "inputs_changed": bool(project.get("inputs_changed")),
                "exports": [
                    {"job_id": job["id"], "url": f"/api/projects/{project['id']}/film?job_id={job['id']}"}
                    for job in jobs
                    if self.film(job["id"]) is not None
                ],
            }
        )
        # Input names are plain basenames; avoid rewriting legitimate display names.
        public_inputs = result.pop("inputs")
        cleaned = self.clean(result)
        cleaned["inputs"] = public_inputs
        return cleaned

    def config(self, project: dict[str, Any], job: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        snapshot = project.get("pipeline_snapshot")
        if not isinstance(snapshot, dict):
            snapshot = snapshot_config(self.settings)
        from auto_amv.core.runtime_config import effective_features

        config = build_project_config(snapshot, project.get("edit_mode") or "balanced", project["settings"],
                                      features=effective_features(self.settings))
        if job is not None:
            rhythm = read_json(self.store.directory(job["id"]) / "work" / "rhythm.json", {}) or {}
            if rhythm:
                config = refine_style_from_song(config, rhythm)
        if not project["settings"].get("use_character", True):
            config.setdefault("editing", {})["character_weight"] = 0.0
        return config

    def capacity(self) -> None:
        active = sum(
            1
            for job in self.store.list_jobs(limit=1_000_000)
            if job.get("status") in ACTIVE
        )
        if active >= self.settings.max_queued_jobs:
            raise HTTPException(status_code=429, detail="目前工作過多，請稍後再試")

    def refresh_job_settings(self, project: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        directory = self.store.directory(job["id"])
        inputs = dict(job.get("inputs") or {})
        settings = project["settings"]
        inputs.update(
            {
                "beats_per_cut": settings.get("beats_per_cut", 0),
                "style": project["edit_mode"],
                "use_character": settings.get("use_character", True),
                "use_vocals": settings.get("use_vocals", False),
                "params": deepcopy(settings.get("params") or {}),
            }
        )
        write_json(directory / "pipeline_snapshot.json", project.get("pipeline_snapshot") or snapshot_config(self.settings))
        return self.store.update(job["id"], inputs=inputs, project_id=project["id"])

    def start(self, project: dict[str, Any], mode: str) -> dict[str, Any]:
        if mode not in {"direct", "analyze", "continue"}:
            raise HTTPException(status_code=400, detail="不支援的開始模式")
        self.ensure_subtitles_idle(project)
        self.capacity()
        if mode == "continue":
            job = self.job(project)
            assert job is not None
            directory = self.store.directory(job["id"])
            if not (job.get("analysis_only") or (job.get("run_mode") == "continue" and job.get("status") in {"failed", "cancelled"})):
                raise HTTPException(status_code=409, detail="這個專案沒有等待繼續的分析工作")
            if project.get("inputs_changed"):
                raise HTTPException(status_code=409, detail="專案素材已變更，請重新開始分析或生成")
            if not (directory / "work" / "scenes.json").exists():
                raise HTTPException(status_code=409, detail="分析結果尚未完成")
            job = self.refresh_job_settings(project, job)
            inputs = dict(job.get("inputs") or {})
            inputs["review_render"] = False
            (directory / "cancel.requested").unlink(missing_ok=True)
            self.store.update(
                job["id"],
                status="queued",
                progress=60,
                message="繼續編排與渲染，已排隊",
                error=None,
                inputs=inputs,
                run_mode="continue",
                cancelled=False,
                cancel_requested=False,
            )
            project["status"] = "in_progress"
            project["status_explicit"] = False
            self.save(project, "continue", "繼續編排與渲染", job["id"])
            self.worker.submit(job["id"])
            return project

        inputs = project.get("inputs") or {}
        if not inputs.get("videos") or not inputs.get("audio"):
            raise HTTPException(status_code=400, detail="請先上傳影片與音樂")
        sources = [self.input_path(project, item) for item in inputs["videos"]]
        audio_source = self.input_path(project, inputs["audio"])
        lyrics_source = self.input_path(project, inputs["lyrics"]) if inputs.get("lyrics") else None
        for source in sources + [audio_source] + ([lyrics_source] if lyrics_source else []):
            if not source.is_file():
                raise HTTPException(status_code=409, detail="專案素材檔案不存在，請重新上傳")

        record = self.store.create()
        job_id = record["id"]
        directory = self.store.directory(job_id)
        try:
            self.store.update(job_id, project_id=project["id"])
            video_names = []
            video_meta = []
            for index, (source, item) in enumerate(zip(sources, inputs["videos"])):
                name = f"video_{index:02d}{source.suffix.lower()}"
                link_file(source, directory / "input" / name)
                video_names.append(name)
                video_meta.append(
                    {
                        "name": name,
                        "original_name": item.get("original_name") or name,
                        "bytes": int(item.get("bytes") or 0),
                        "duration": float(item.get("duration") or 0.0),
                    }
                )
            audio_name = f"audio{audio_source.suffix.lower()}"
            link_file(audio_source, directory / "input" / audio_name)
            lyrics_name = None
            if lyrics_source is not None:
                lyrics_name = f"lyrics{lyrics_source.suffix.lower()}"
                link_file(lyrics_source, directory / "input" / lyrics_name)
            settings = project["settings"]
            write_json(
                directory / "pipeline_snapshot.json",
                project.get("pipeline_snapshot") or snapshot_config(self.settings),
            )
            self.store.update(
                job_id,
                project_id=project["id"],
                run_mode=mode,
                analysis_only=mode == "analyze",
                inputs={
                    "videos": video_names,
                    "video_meta": video_meta,
                    "audio": audio_name,
                    "audio_original_name": str(inputs["audio"].get("original_name") or audio_name),
                    "lyrics": lyrics_name,
                    "beats_per_cut": int(settings.get("beats_per_cut") or 0),
                    "style": project["edit_mode"],
                    "use_character": bool(settings.get("use_character", True)),
                    "use_vocals": bool(settings.get("use_vocals", False)),
                    "params": deepcopy(settings.get("params") or {}),
                },
                status="queued",
                message="已排隊",
            )
            project["job_ids"] = list(project.get("job_ids") or []) + [job_id]
            project["exports"] = list(dict.fromkeys(list(project.get("exports") or []) + [job_id]))
            project["active_job_id"] = job_id
            project["status"] = "in_progress"
            project["status_explicit"] = False
            project["inputs_changed"] = False
            self.save(
                project,
                "analyze" if mode == "analyze" else "start",
                "開始分析素材" if mode == "analyze" else "開始自動剪輯",
                job_id,
            )
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self.worker.submit(job_id)
        return project

    def duplicate(self, project: dict[str, Any]) -> dict[str, Any]:
        if self.busy(project):
            raise HTTPException(status_code=409, detail="專案仍在處理中，無法複製")
        copied = deepcopy(project)
        new_project_id = new_id()
        target_project = self.directory(new_project_id)
        mapping: dict[str, str] = {}
        created_dirs: list[Path] = [target_project]
        try:
            target_project.mkdir(parents=True)
            (target_project / "input").mkdir()
            for job in self.jobs(project):
                mapping[job["id"]] = new_id()

            def rewrite(value: Any) -> Any:
                if isinstance(value, dict):
                    return {key: rewrite(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [rewrite(item) for item in value]
                if isinstance(value, str):
                    text = value
                    for old, new in mapping.items():
                        if old in text:
                            text = text.replace(old, new)
                    return text
                return value

            for old_id, new_job_id in mapping.items():
                source_job = self.store.directory(old_id)
                target_job = self.store.directory(new_job_id)
                created_dirs.append(target_job)
                self._copy_tree(source_job, target_job, rewrite)
                source_export = export_dir(self.settings.exports_dir, old_id)
                target_export = export_dir(self.settings.exports_dir, new_job_id)
                if source_export.exists():
                    created_dirs.append(target_export)
                    self._copy_tree(source_export, target_export, rewrite)
                self.store.update(new_job_id, project_id=new_project_id, cancel_requested=False)
                if not (target_job / "pipeline_snapshot.json").exists():
                    write_json(target_job / "pipeline_snapshot.json", project.get("pipeline_snapshot") or snapshot_config(self.settings))

            def copy_input(item: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
                if not item:
                    return None
                result = deepcopy(item)
                if item.get("source_job"):
                    if item["source_job"] not in mapping:
                        raise HTTPException(status_code=404, detail="找不到專案素材")
                    result["source_job"] = mapping[item["source_job"]]
                else:
                    source = self.input_path(project, item)
                    if source.is_file():
                        link_file(source, target_project / "input" / item["name"])
                return result

            inputs = project.get("inputs") or {}
            copied["inputs"] = {
                "videos": [copy_input(item) for item in inputs.get("videos") or []],
                "audio": copy_input(inputs.get("audio")),
                "lyrics": copy_input(inputs.get("lyrics")),
            }
            copied["id"] = new_project_id
            copied["name"] = (str(project["name"])[:110] + "（副本）")
            copied["job_ids"] = [mapping[item] for item in project.get("job_ids") or [] if item in mapping]
            copied["exports"] = list(copied["job_ids"])
            copied["active_job_id"] = mapping.get(project.get("active_job_id"))
            copied["created_at"] = now()
            copied["revision"] = 0
            copied["legacy"] = False
            status = self.derived_status(project)
            if status in READONLY:
                status = project.get("previous_status") or "draft"
                copied["status"] = status
                copied["previous_status"] = None
                copied["status_explicit"] = False
            else:
                copied["status"] = status
            copied["history"] = rewrite(copied.get("history") or [])
            self.save(copied, "duplicate", "已複製專案")
            return copied
        except BaseException:
            for directory in reversed(created_dirs):
                shutil.rmtree(directory, ignore_errors=True)
            raise

    def _copy_tree(self, source: Path, target: Path, rewrite: Any) -> None:
        target.mkdir(parents=True, exist_ok=True)
        media = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".flac", ".m4a", ".ogg"}
        for root, dirs, files in os.walk(source, followlinks=False):
            root_path = Path(root)
            dirs[:] = [name for name in dirs if not (root_path / name).is_symlink()]
            relative = root_path.relative_to(source)
            destination = target / relative
            destination.mkdir(parents=True, exist_ok=True)
            for name in files:
                src = root_path / name
                if src.is_symlink() or name == "cancel.requested" or name.endswith(".tmp"):
                    continue
                dst = destination / name
                if src.suffix.lower() in media:
                    link_file(src, dst)
                elif src.suffix.lower() == ".json":
                    try:
                        payload = json.loads(src.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        shutil.copy2(src, dst)
                    else:
                        write_json(dst, rewrite(payload))
                else:
                    shutil.copy2(src, dst)

    def permanent_delete(self, project: dict[str, Any]) -> None:
        if project.get("status") != "trashed":
            raise HTTPException(status_code=409, detail="只能永久刪除回收桶中的專案")
        if self.busy(project):
            raise HTTPException(status_code=409, detail="專案仍在處理中")
        others = {
            job_id
            for other in self.all()
            if other["id"] != project["id"]
            for job_id in other.get("job_ids") or []
        }
        targets: list[tuple[Path, Path]] = []
        for job_id in project.get("job_ids") or []:
            if job_id in others:
                raise HTTPException(status_code=409, detail="工作同時屬於其他專案，無法刪除")
            try:
                directory = self.store.directory(job_id)
                exported = export_dir(self.settings.exports_dir, job_id)
            except PathSandboxError as exc:
                raise HTTPException(status_code=404, detail="找不到這個專案的工作") from exc
            job = read_json(directory / "job.json")
            if isinstance(job, dict) and job.get("project_id") not in (None, project["id"]):
                raise HTTPException(status_code=409, detail="工作不屬於這個專案，無法刪除")
            targets.extend([(directory, self.settings.jobs_dir), (exported, self.settings.exports_dir)])
        targets.append((self.directory(project["id"]), self.root))
        for path, root in targets:
            ensure_within(path, root)
            if path.resolve() == root.resolve():
                raise HTTPException(status_code=400, detail="刪除路徑無效")
        # Keep the project record until its jobs are removed so deletion can be retried.
        for path, _root in targets:
            if path.is_symlink():
                path.unlink()
            elif path.exists():
                shutil.rmtree(path)
