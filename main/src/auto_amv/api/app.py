from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from auto_amv import __version__
from auto_amv.api.analysis import load_public_analysis
from auto_amv.api.errors import mount_error_reporting
from auto_amv.core import error_report
from auto_amv.api.review import (
    ReviewError,
    commit_review_plan,
    list_candidates,
    load_plan,
    load_public_review,
    preview_review_plan,
    public_review_error,
    replan_review,
    save_review_beats,
    save_review_lyrics,
    save_review_sections,
    save_review_marks,
    save_review_scenes,
)
from auto_amv.api.security import (
    AccessControlMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    apply_session_cookie,
    clear_session_cookie,
    request_authenticated,
    token_matches,
)
from auto_amv.api.uploads import save_upload
from auto_amv.core.public_errors import public_upload_error
from auto_amv.core.logging import setup_logging
from auto_amv.core.media_types import AUDIO_EXTENSIONS, LYRICS_EXTENSIONS, VIDEO_EXTENSIONS
from auto_amv.core.exports import (
    chart_path,
    export_dir,
    film_mime,
    film_path,
    organize_output,
    publish_job_export,
    subtitle_path,
)
from auto_amv.core.paths import PathSandboxError
from auto_amv.core.runtime_config import (
    SettingsError,
    apply_job_params,
    apply_pipeline_overlay,
    apply_settings_update,
    effective_features,
    effective_llm,
    effective_resources,
    load_overlay,
    public_settings,
    reset_settings,
    validate_job_params,
)
from auto_amv.core.model_features import feature_enabled
from auto_amv.core.settings import Settings, get_settings
from auto_amv.pipeline.llm_agent import AGENT_TOOLS
from auto_amv.pipeline.llm_client import test_llm_connection
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker
from auto_amv.pipeline.capabilities import detect_capabilities
from auto_amv.pipeline.composer import rewrite_subtitles
from auto_amv.pipeline.probe import MediaProbeError, probe_media, run_command
from auto_amv.pipeline.styles import STYLE_PRESETS, normalize_style

logger = logging.getLogger(__name__)


class LoginRequest(BaseModel):
    token: str = Field(min_length=1, max_length=256)


class SubtitleRequest(BaseModel):
    size: int = Field(default=56, ge=18, le=400)
    margin: int = Field(default=48, ge=12, le=400)
    burn: bool = False
    subtitle_output: Optional[str] = None


class LlmTestRequest(BaseModel):
    base_url: Optional[str] = Field(default=None, max_length=300)
    model: Optional[str] = Field(default=None, max_length=80)
    api_key: Optional[str] = Field(default=None, max_length=512)


class ReviewMarkItem(BaseModel):
    index: int = Field(ge=0)
    marks: list[str] = Field(default_factory=list)
    comment: str = Field(default="", max_length=200)
    locked: bool = False


class ReviewMarksRequest(BaseModel):
    clips: list[ReviewMarkItem] = Field(default_factory=list)


class ReviewEditItem(BaseModel):
    index: int = Field(ge=0)
    timeline_end: Optional[float] = None
    video_id: Optional[str] = Field(default=None, max_length=40)
    scene_id: Optional[int] = None
    source_start: Optional[float] = None
    source_duration: Optional[float] = None
    source_end: Optional[float] = None
    transition: Optional[str] = Field(default=None, max_length=20)


class ReviewEditRequest(BaseModel):
    clips: list[ReviewEditItem] = Field(default_factory=list)


class ReviewSceneItem(BaseModel):
    video_id: Optional[str] = Field(default=None, max_length=40)
    scene_id: Optional[int] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    index: Optional[int] = None
    source_start: Optional[float] = None
    source_duration: Optional[float] = None
    source_end: Optional[float] = None


class ReviewScenesRequest(BaseModel):
    scenes: list[ReviewSceneItem] = Field(default_factory=list)
    clips: list[ReviewSceneItem] = Field(default_factory=list)


class ReviewBeatsRequest(BaseModel):
    beat_times: list[float] = Field(default_factory=list)
    manual_beat_times: list[float] = Field(default_factory=list)


class ReviewSongSectionItem(BaseModel):
    start: float
    end: float
    label: str = Field(default="verse", max_length=20)


class ReviewSongSectionsRequest(BaseModel):
    sections: list[ReviewSongSectionItem] = Field(default_factory=list)


class ReviewLyricItem(BaseModel):
    start: float
    end: float
    text: str = Field(default="", max_length=200)
    x: Optional[float] = Field(default=None, ge=0, le=1)
    y: Optional[float] = Field(default=None, ge=0, le=1)


class ReviewLyricsRequest(BaseModel):
    lyrics: list[ReviewLyricItem] = Field(default_factory=list)


def _video_meta(path) -> dict[str, object]:
    info = probe_media(path)
    return {
        "name": path.name,
        "bytes": int(path.stat().st_size),
        "duration": float(info.get("duration") or 0.0),
    }


async def _save_video_batch(
    videos: list[UploadFile],
    input_dir,
    max_bytes: int,
    start_index: int,
) -> tuple[list[str], list[dict[str, object]]]:
    saved: list[str] = []
    meta: list[dict[str, object]] = []
    for offset, upload in enumerate(videos):
        path = await save_upload(
            upload,
            input_dir,
            VIDEO_EXTENSIONS,
            "video",
            max_bytes,
            f"video_{start_index + offset:02d}",
        )
        saved.append(path.name)
        meta.append(_video_meta(path))
    return saved, meta


def _assert_job_capacity(settings: Settings, videos: list[str], video_meta: list[dict[str, object]]) -> None:
    if len(videos) > settings.max_videos_per_job:
        raise ValueError(f"一次最多 {settings.max_videos_per_job} 部影片，這次選了 {len(videos)} 部")
    total_bytes = sum(int(item.get("bytes") or 0) for item in video_meta)
    if total_bytes > settings.max_job_upload_bytes:
        raise ValueError("這批素材超過整份工作的大小上限")


def create_app() -> FastAPI:
    settings = get_settings()
    if settings.is_desktop:
        from auto_amv.desktop.relocate import relocate_data

        settings.output_dir.mkdir(parents=True, exist_ok=True)
        relocate_data(settings.output_dir, settings.models_dir)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    settings.exports_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    organize_output(settings.output_dir, settings.jobs_dir, settings.exports_dir)
    setup_logging(settings.logs_dir, settings.log_level)
    error_report.setup(settings)

    store = JobStore(settings.jobs_dir)
    worker = JobWorker(settings, store)
    from auto_amv.jobs.projects import ProjectService

    projects = ProjectService(settings, store, worker)
    try:
        projects.migrate()
    except Exception:
        logger.exception("legacy project migration failed")
    worker.start()
    docs_url = "/docs" if settings.enable_docs and not settings.is_production else None
    app = FastAPI(
        title="自動剪歌姬",
        version=__version__,
        docs_url=docs_url,
        redoc_url=None,
        openapi_url="/openapi.json" if docs_url else None,
    )
    mount_error_reporting(app)
    app.add_middleware(SecurityHeadersMiddleware, production=settings.is_production)
    app.add_middleware(AccessControlMiddleware, settings=settings)
    app.add_middleware(RateLimitMiddleware, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Access-Token", "Range"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_host_list)

    @app.get("/api/health")
    def health() -> dict[str, object]:
        ffmpeg_ok = True
        try:
            run_command(["ffmpeg", "-version"], timeout=10)
        except MediaProbeError:
            ffmpeg_ok = False
        capabilities = detect_capabilities(settings.models_dir)
        resources = effective_resources(settings, sample=False)
        # Report whether the next analysis will use each model.
        switches = {"features": effective_features(settings)}
        for name in switches["features"]:
            capabilities[name] = bool(capabilities.get(name)) and feature_enabled(
                switches, name, bool(resources.get("gpu_enabled"))
            )
        capabilities["llm"] = bool(effective_llm(settings)["api_key"])
        capabilities["mcp_tools"] = True
        return {
            "status": "ok",
            "version": __version__,
            "ffmpeg": ffmpeg_ok,
            "auth_required": settings.auth_required,
            "capabilities": capabilities,
            "limits": {
                "max_videos": settings.max_videos_per_job,
                "max_upload_mb": settings.max_upload_mb,
                "max_videos_per_batch": settings.max_videos_per_batch,
                "max_batch_upload_mb": settings.max_batch_upload_mb,
                "max_batch_duration_sec": settings.max_batch_duration_sec,
                "max_job_upload_mb": settings.max_job_upload_mb,
            },
            "resources": resources,
        }

    @app.get("/api/session")
    def session(request: Request) -> dict[str, object]:
        return {
            "auth_required": settings.auth_required,
            "authenticated": request_authenticated(request, settings),
        }

    @app.post("/api/login")
    def login(payload: LoginRequest, response: Response) -> dict[str, object]:
        if not settings.auth_required:
            return {"ok": True, "auth_required": False}
        if not token_matches(payload.token, settings.access_token):
            raise HTTPException(status_code=401, detail="存取權杖不正確")
        apply_session_cookie(response, settings.access_token, settings)
        return {"ok": True, "auth_required": True}

    @app.post("/api/logout")
    def logout(response: Response) -> dict[str, object]:
        clear_session_cookie(response)
        return {"ok": True}

    @app.get("/api/settings")
    def get_runtime_settings() -> dict[str, object]:
        payload = public_settings(settings)
        payload["tools"] = list(AGENT_TOOLS)
        return payload

    @app.post("/api/settings")
    def save_runtime_settings(payload: dict[str, object]) -> dict[str, object]:
        try:
            saved = apply_settings_update(settings, payload)
        except SettingsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        saved["tools"] = list(AGENT_TOOLS)
        return saved

    @app.post("/api/settings/reset")
    def reset_runtime_settings() -> dict[str, object]:
        payload = reset_settings(settings)
        payload["tools"] = list(AGENT_TOOLS)
        return payload

    @app.post("/api/settings/llm/test")
    def test_runtime_llm(payload: LlmTestRequest) -> dict[str, object]:
        current = effective_llm(settings)
        api_key = (payload.api_key or "").strip() or current["api_key"]
        result = test_llm_connection(
            base_url=(payload.base_url or current["base_url"]),
            api_key=api_key,
            model=(payload.model or current["model"]),
            development=not settings.is_production,
        )
        return result

    @app.get("/api/styles")
    def styles() -> dict[str, object]:
        return {
            "styles": [
                {"id": key, "label": value["label"], "beats_per_cut": value["beats_per_cut"]}
                for key, value in STYLE_PRESETS.items()
            ]
        }

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, object]:
        return {"jobs": store.list_jobs()}

    @app.post("/api/jobs")
    async def create_job(
        videos: list[UploadFile] = File(...),
        audio: UploadFile = File(...),
        lyrics: Optional[UploadFile] = File(None),
        beats_per_cut: int = Form(0),
        style: str = Form("balanced"),
        use_character: bool = Form(True),
        use_vocals: bool = Form(False),
        params: str = Form("{}"),
        defer_start: bool = Form(False),
    ) -> dict[str, object]:
        if not videos:
            raise HTTPException(status_code=400, detail="至少需要一部影片")
        if len(videos) > settings.max_videos_per_job:
            raise HTTPException(
                status_code=400,
                detail=f"一次最多 {settings.max_videos_per_job} 部影片，這次選了 {len(videos)} 部",
            )
        if store.count_active() >= settings.max_queued_jobs:
            raise HTTPException(status_code=429, detail="目前工作過多，請稍後再試")
        if beats_per_cut < 0 or beats_per_cut > 16:
            raise HTTPException(status_code=400, detail="beats_per_cut 超出允許範圍")
        try:
            style_id = normalize_style(style)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            import json

            job_params = validate_job_params(json.loads(params or "{}"))
        except (SettingsError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="工作參數未通過檢查") from exc

        record = store.create()
        job_id = record["id"]
        input_dir = store.directory(job_id) / "input"
        total_limit = settings.max_upload_bytes
        try:
            saved_videos, video_meta = await _save_video_batch(
                videos,
                input_dir,
                total_limit,
                start_index=0,
            )
            _assert_job_capacity(settings, saved_videos, video_meta)
            audio_path = await save_upload(
                audio,
                input_dir,
                AUDIO_EXTENSIONS,
                "audio",
                total_limit,
                "audio",
            )
            lyrics_name = None
            if lyrics is not None and lyrics.filename:
                lyrics_path = await save_upload(
                    lyrics,
                    input_dir,
                    LYRICS_EXTENSIONS,
                    "lyrics",
                    min(total_limit, 2 * 1024 * 1024),
                    "lyrics",
                )
                lyrics_name = lyrics_path.name
        except ValueError as exc:
            public_error = public_upload_error(str(exc))
            store.update(job_id, status="failed", message="上傳失敗", error=public_error)
            raise HTTPException(status_code=400, detail=public_error) from exc

        store.update(
            job_id,
            inputs={
                "videos": saved_videos,
                "video_meta": video_meta,
                "audio": audio_path.name,
                "lyrics": lyrics_name,
                "beats_per_cut": beats_per_cut,
                "style": style_id,
                "use_character": use_character,
                "use_vocals": use_vocals,
                "params": job_params,
            },
            status="uploading" if defer_start else "queued",
            message="已接收第 1 批素材" if defer_start else "已排隊",
        )
        if not defer_start:
            worker.submit(job_id)
        return store.get(job_id)

    @app.post("/api/jobs/{job_id}/videos")
    async def append_job_videos(
        job_id: str,
        videos: list[UploadFile] = File(...),
    ) -> dict[str, object]:
        try:
            record = store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "uploading":
            raise HTTPException(status_code=409, detail="這個工作已不在接收素材")
        if not videos:
            raise HTTPException(status_code=400, detail="至少需要一部影片")
        inputs = dict(record.get("inputs") or {})
        saved_videos = list(inputs.get("videos") or [])
        video_meta = list(inputs.get("video_meta") or [])
        if len(saved_videos) + len(videos) > settings.max_videos_per_job:
            raise HTTPException(
                status_code=400,
                detail=f"一次最多 {settings.max_videos_per_job} 部影片，這次會變成 {len(saved_videos) + len(videos)} 部",
            )
        try:
            new_names, new_meta = await _save_video_batch(
                videos,
                store.directory(job_id) / "input",
                settings.max_upload_bytes,
                start_index=len(saved_videos),
            )
        except ValueError as exc:
            public_error = public_upload_error(str(exc))
            store.update(job_id, status="failed", message="上傳失敗", error=public_error)
            raise HTTPException(status_code=400, detail=public_error) from exc
        saved_videos.extend(new_names)
        video_meta.extend(new_meta)
        try:
            _assert_job_capacity(settings, saved_videos, video_meta)
        except ValueError as exc:
            store.update(job_id, status="failed", message="上傳失敗", error=str(exc))
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        inputs["videos"] = saved_videos
        inputs["video_meta"] = video_meta
        store.update(
            job_id,
            inputs=inputs,
            message=f"已接收 {len(saved_videos)} 部影片",
        )
        return store.get(job_id)

    @app.post("/api/jobs/{job_id}/start")
    def start_job(job_id: str) -> dict[str, object]:
        try:
            record = store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "uploading":
            raise HTTPException(status_code=409, detail="這個工作已不在等待開始")
        inputs = record.get("inputs") or {}
        if not inputs.get("videos") or not inputs.get("audio"):
            raise HTTPException(status_code=400, detail="素材尚未收齊，無法開始剪輯")
        store.update(job_id, status="queued", progress=0, message="已排隊", error=None)
        worker.submit(job_id)
        return store.get(job_id)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        try:
            return store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=503, detail="工作狀態正在更新，請稍後再試") from exc

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict[str, object]:
        try:
            record = store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        allowed_retry = {"failed", "succeeded"}
        if record.get("project_id"):
            allowed_retry.add("cancelled")
        if record.get("status") not in allowed_retry:
            raise HTTPException(status_code=409, detail="工作仍在處理中")
        if record.get("project_id"):
            directory = store.directory(job_id)
            (directory / "cancel.requested").unlink(missing_ok=True)
            store.update(job_id, cancelled=False, cancel_requested=False)
            plan_path = directory / "work" / "edit_decision.json"
            if not record.get("analysis_only") and plan_path.exists():
                from auto_amv.core.project_io import read_json

                plan = read_json(plan_path, {}) or {}
                if plan.get("clips"):
                    inputs = dict(record.get("inputs") or {})
                    inputs["review_render"] = True
                    owner = projects.get(str(record["project_id"]))
                    if owner.get("active_job_id") == job_id:
                        from auto_amv.pipeline import project_edit

                        cuts = project_edit.get_cuts(directory, persist=False)
                        if cuts.get("pending") or project_edit.materials_pending(directory):
                            raise HTTPException(status_code=409, detail="還有未套用的調整，請從輸出設定或人工審核重新渲染")
                        projects.refresh_job_settings(owner, store.get(job_id))
                    store.update(
                        job_id,
                        status="queued",
                        progress=0,
                        message="依已保存的剪輯重新剪切並渲染",
                        error=None,
                        inputs=inputs,
                        render_pending=True,
                    )
                    worker.submit(job_id)
                    return store.get(job_id)
        store.update(job_id, status="queued", progress=0, message="重新排隊", error=None, result=None)
        worker.submit(job_id)
        return store.get(job_id)

    @app.get("/api/jobs/{job_id}/analysis")
    def job_analysis(job_id: str) -> dict[str, object]:
        try:
            store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        payload = load_public_analysis(directory)
        if payload is None:
            raise HTTPException(status_code=409, detail="分析結果尚未完成")
        return payload

    @app.get("/api/jobs/{job_id}/timeline/{chart_name}")
    def job_timeline_chart(job_id: str, chart_name: str) -> FileResponse:
        allowed = {
            "color_curve.png",
            "spectrogram.png",
            "color_spectrum_compare.png",
        }
        if chart_name not in allowed:
            raise HTTPException(status_code=404, detail="找不到檢查圖")
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="成片尚未完成")
        try:
            export_directory = export_dir(settings.exports_dir, job_id)
        except PathSandboxError as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        chart = chart_path(directory, export_directory, chart_name)
        if not chart.exists():
            raise HTTPException(status_code=404, detail="找不到檢查圖")
        return FileResponse(chart, media_type="image/png", filename=chart_name)

    @app.get("/api/jobs/{job_id}/download")
    def download_job(job_id: str) -> FileResponse:
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="成片尚未完成")
        try:
            export_directory = export_dir(settings.exports_dir, job_id)
        except PathSandboxError as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        result = film_path(directory, export_directory)
        if not result.exists():
            raise HTTPException(status_code=404, detail="找不到成片")
        return FileResponse(
            result,
            media_type=film_mime(result),
            filename=f"auto-amv-{job_id[:8]}{result.suffix.lower() or '.mp4'}",
        )

    @app.get("/api/jobs/{job_id}/subtitles")
    def download_subtitles(job_id: str) -> FileResponse:
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="字幕尚未完成")
        try:
            export_directory = export_dir(settings.exports_dir, job_id)
        except PathSandboxError as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        sidecar = subtitle_path(directory, export_directory)
        if not sidecar.exists():
            raise HTTPException(status_code=404, detail="找不到字幕檔")
        return FileResponse(sidecar, media_type="text/plain", filename=f"auto-amv-{job_id[:8]}.ass")

    @app.post("/api/jobs/{job_id}/subtitles")
    def resize_subtitles(job_id: str, payload: SubtitleRequest) -> dict[str, object]:
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="成片尚未完成")
        from auto_amv.api.review import load_lyrics
        from auto_amv.api.subtitles import project_subtitles
        from auto_amv.core.project_io import LOCK
        from auto_amv.pipeline.subtitles import validate_settings

        mode = payload.subtitle_output or ("burn" if payload.burn else "none")
        if mode not in {"burn", "embed", "none"}:
            raise HTTPException(status_code=400, detail="不支援的字幕輸出方式")
        lyrics_path = directory / "work" / "lyrics.json"
        lyrics = load_lyrics(directory)
        if not lyrics_path.exists() and not lyrics:
            raise HTTPException(status_code=404, detail="這個工作沒有歌詞")
        audio_name = record["inputs"]["audio"]
        config = _review_config(record)
        project = None
        styled = None
        if record.get("project_id"):
            project = projects.get(str(record["project_id"]))
            if project.get("active_job_id") != job_id:
                raise HTTPException(status_code=409, detail="請先切換到這個工作版本再編輯")
            projects.mutable(project["id"])
            if project.get("status") == "completed":
                raise HTTPException(status_code=409, detail="專案已完成，請先改回進行中")
            config = projects.config(project, record)
            render = dict(config.get("render") or {})
            scale = 1080.0 / max(1.0, min(float(render.get("width") or 1280), float(render.get("height") or 720)))
            styled = project_subtitles(projects, project, record)
            try:
                styled.update(
                    validate_settings(
                        {
                            "size": max(24, min(200, int(round(payload.size * scale)))),
                            "margin": max(0, min(400, int(round(payload.margin * scale)))),
                        }
                    )
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            config["subtitles"] = styled
        config.setdefault("render", {})
        config["render"] = {**config["render"], "subtitle_output": mode, "burn_subtitles": mode == "burn"}
        try:
            export_directory = export_dir(settings.exports_dir, job_id)
            export_directory.mkdir(parents=True, exist_ok=True)
            output_path = film_path(directory, export_directory)
            if not output_path.exists():
                raise FileNotFoundError("找不到成片")
            if mode == "embed" and output_path.suffix.lower() != ".mkv":
                raise HTTPException(status_code=400, detail="只有 MKV 可以封裝字幕軌")
            rewrite_subtitles(
                work_dir=directory / "work" / "render",
                output_path=output_path,
                audio_path=directory / "input" / audio_name,
                lyrics=lyrics,
                config=config,
                font_size=payload.size,
                margin=payload.margin,
                burn=payload.burn,
            )
            publish_job_export(directory, export_directory, record.get("result") or {})
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        result = dict(record.get("result") or {})
        result["subtitle_size"] = payload.size
        result["subtitle_margin"] = payload.margin
        result["burn_subtitles"] = mode == "burn"
        result["subtitle_output"] = mode
        with LOCK:
            store.update(job_id, result=result)
            if project is not None and styled is not None:
                current = projects.get(project["id"])
                params = current["settings"].setdefault("params", {})
                params["subtitles"] = styled
                render_params = params.setdefault("render", {})
                render_params["subtitle_output"] = mode
                render_params["burn_subtitles"] = mode == "burn"
                projects.save(current)
        return {"ok": True, "size": payload.size, "margin": payload.margin, "burn": payload.burn}

    def _review_record(job_id: str) -> tuple[dict[str, object], object]:
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        status = record.get("status")
        if status in {"uploading", "queued", "running"}:
            raise HTTPException(status_code=409, detail="工作仍在處理中")
        if status != "succeeded":
            raise HTTPException(status_code=409, detail="請先完成自動剪輯")
        try:
            load_plan(directory)
        except ReviewError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return record, directory

    def _review_config(record: dict[str, object]) -> dict[str, object]:
        if record.get("project_id"):
            from auto_amv.core.project_settings import build_project_config, job_snapshot

            snapshot = job_snapshot(store.directory(str(record["id"])))
            if snapshot is not None:
                inputs = record.get("inputs") or {}
                return build_project_config(
                    snapshot,
                    str(inputs.get("style") or "balanced"),
                    inputs,
                    features=effective_features(settings),
                )
        overlay = load_overlay(settings)
        config = apply_pipeline_overlay(settings.pipeline_config(), overlay)
        return apply_job_params(config, (record.get("inputs") or {}).get("params") or {})

    @app.get("/api/jobs/{job_id}/review")
    def get_review(job_id: str) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=409, detail=public_review_error(exc)) from exc

    @app.put("/api/jobs/{job_id}/review")
    def put_review(job_id: str, payload: ReviewMarksRequest) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            plan = load_plan(directory)
            save_review_marks(directory, job_id, payload.model_dump(), len(plan.get("clips") or []))
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.get("/api/jobs/{job_id}/review/candidates")
    def review_candidates(job_id: str, index: int = Query(ge=0)) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            return list_candidates(directory, index)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.post("/api/jobs/{job_id}/review/preview")
    def preview_review(job_id: str, payload: ReviewEditRequest) -> dict[str, object]:
        record, directory = _review_record(job_id)
        try:
            return preview_review_plan(
                directory,
                payload.model_dump(),
                config=_review_config(record),
                draft=bool(record.get("project_id")),
            )
        except ReviewError as exc:
            message = public_review_error(exc)
            detail = {"message": message, "conflicts": exc.conflicts} if exc.conflicts else message
            raise HTTPException(status_code=400, detail=detail) from exc

    @app.post("/api/jobs/{job_id}/review/render")
    def render_review(job_id: str, payload: ReviewEditRequest) -> dict[str, object]:
        record, directory = _review_record(job_id)
        try:
            commit_review_plan(directory, payload.model_dump(), config=_review_config(record))
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc
        inputs = dict(record.get("inputs") or {})
        inputs["review_render"] = True
        store.update(
            job_id,
            status="queued",
            progress=0,
            message="審核重渲染已排隊",
            error=None,
            inputs=inputs,
        )
        worker.submit(job_id)
        return store.get(job_id)

    @app.put("/api/jobs/{job_id}/review/scenes")
    def put_review_scenes(job_id: str, payload: ReviewScenesRequest) -> dict[str, object]:
        record, directory = _review_record(job_id)
        try:
            save_review_scenes(directory, job_id, payload.model_dump(), config=_review_config(record))
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.put("/api/jobs/{job_id}/review/beats")
    def put_review_beats(job_id: str, payload: ReviewBeatsRequest) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            save_review_beats(directory, job_id, payload.model_dump())
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.put("/api/jobs/{job_id}/review/lyrics")
    def put_review_lyrics(job_id: str, payload: ReviewLyricsRequest) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            save_review_lyrics(directory, job_id, payload.model_dump())
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.put("/api/jobs/{job_id}/review/sections")
    def put_review_sections(job_id: str, payload: ReviewSongSectionsRequest) -> dict[str, object]:
        _record, directory = _review_record(job_id)
        try:
            save_review_sections(directory, job_id, payload.model_dump())
            return load_public_review(directory, job_id)
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc

    @app.post("/api/jobs/{job_id}/review/replan")
    def post_review_replan(job_id: str) -> dict[str, object]:
        record, directory = _review_record(job_id)
        try:
            replan_review(directory, config=_review_config(record))
        except ReviewError as exc:
            raise HTTPException(status_code=400, detail=public_review_error(exc)) from exc
        inputs = dict(record.get("inputs") or {})
        inputs["review_render"] = True
        store.update(
            job_id,
            status="queued",
            progress=0,
            message="審核重排已排隊",
            error=None,
            inputs=inputs,
        )
        worker.submit(job_id)
        return store.get(job_id)

    from auto_amv.api.projects import create_router

    app.include_router(create_router(projects))
    app.state.projects = projects

    @app.middleware("http")
    async def protect_project_jobs(request: Request, call_next):
        import re

        from fastapi.responses import JSONResponse

        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            match = re.match(r"^/api/jobs/([a-f0-9]{32})(?:/|$)", request.url.path)
            if match:
                job_id = match.group(1)
                try:
                    job = store.get(job_id)
                except (FileNotFoundError, PathSandboxError, json.JSONDecodeError):
                    job = None
                if job is not None:
                    owner = job.get("project_id")
                    candidates = []
                    if owner:
                        try:
                            candidates = [projects.get(str(owner))]
                        except HTTPException:
                            candidates = []
                    else:
                        # Migrated legacy projects use the original job id when available.
                        try:
                            candidate = projects.get(job_id)
                        except HTTPException:
                            candidate = None
                        if candidate and job_id in (candidate.get("job_ids") or []):
                            candidates = [candidate]
                    if any(project.get("status") in {"archived", "trashed"} for project in candidates):
                        return JSONResponse(
                            status_code=409,
                            content={"detail": "專案已封存或移到回收桶，請先還原"},
                        )
        return await call_next(request)

    if settings.frontend_dir is not None:
        from auto_amv.desktop.web import mount_frontend

        mount_frontend(app, settings, busy=lambda: any(
            job.get("status") in {"queued", "running", "uploading"} for job in store.list_jobs(limit=200)))
    return app


app = create_app()
