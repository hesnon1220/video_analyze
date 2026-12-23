from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from auto_amv import __version__
from auto_amv.api.analysis import load_public_analysis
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
from auto_amv.core.logging import setup_logging
from auto_amv.core.media_types import AUDIO_EXTENSIONS, LYRICS_EXTENSIONS, VIDEO_EXTENSIONS
from auto_amv.core.paths import PathSandboxError
from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker
from auto_amv.pipeline.capabilities import detect_capabilities
from auto_amv.pipeline.composer import rewrite_subtitles
from auto_amv.pipeline.probe import MediaProbeError, run_command
from auto_amv.pipeline.styles import STYLE_PRESETS, normalize_style

logger = logging.getLogger(__name__)


class LoginRequest(BaseModel):
    token: str = Field(min_length=1, max_length=256)


class SubtitleRequest(BaseModel):
    size: int = Field(default=56, ge=18, le=96)
    margin: int = Field(default=48, ge=12, le=160)
    burn: bool = False


def create_app() -> FastAPI:
    settings = get_settings()
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(settings.logs_dir, settings.log_level)

    store = JobStore(settings.jobs_dir)
    worker = JobWorker(settings, store)
    docs_url = "/docs" if settings.enable_docs and not settings.is_production else None
    app = FastAPI(
        title="自動剪歌姬",
        version=__version__,
        docs_url=docs_url,
        redoc_url=None,
        openapi_url="/openapi.json" if docs_url else None,
    )
    app.add_middleware(SecurityHeadersMiddleware, production=settings.is_production)
    app.add_middleware(AccessControlMiddleware, settings=settings)
    app.add_middleware(RateLimitMiddleware, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Access-Token"],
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
        capabilities["llm"] = bool(settings.llm_api_key)
        capabilities["mcp_tools"] = True
        return {
            "status": "ok",
            "version": __version__,
            "ffmpeg": ffmpeg_ok,
            "auth_required": settings.auth_required,
            "capabilities": capabilities,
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
    ) -> dict[str, object]:
        if not videos:
            raise HTTPException(status_code=400, detail="至少需要一部影片")
        if len(videos) > settings.max_videos_per_job:
            raise HTTPException(status_code=400, detail="影片數量超過上限")
        if store.count_active() >= settings.max_queued_jobs:
            raise HTTPException(status_code=429, detail="目前工作過多，請稍後再試")
        if beats_per_cut < 0 or beats_per_cut > 16:
            raise HTTPException(status_code=400, detail="beats_per_cut 超出允許範圍")
        try:
            style_id = normalize_style(style)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        record = store.create()
        job_id = record["id"]
        input_dir = store.directory(job_id) / "input"
        saved_videos: list[str] = []
        total_limit = settings.max_upload_bytes
        try:
            for index, upload in enumerate(videos):
                path = await save_upload(
                    upload,
                    input_dir,
                    VIDEO_EXTENSIONS,
                    "video",
                    total_limit,
                    f"video_{index:02d}",
                )
                saved_videos.append(path.name)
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
            store.update(job_id, status="failed", message="上傳失敗", error=str(exc))
            raise HTTPException(status_code=400, detail="上傳檔案未通過檢查") from exc

        store.update(
            job_id,
            inputs={
                "videos": saved_videos,
                "audio": audio_path.name,
                "lyrics": lyrics_name,
                "beats_per_cut": beats_per_cut,
                "style": style_id,
                "use_character": use_character,
                "use_vocals": use_vocals,
            },
            message="已排隊",
        )
        worker.submit(job_id)
        return store.get(job_id)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        try:
            return store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict[str, object]:
        try:
            record = store.get(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") not in {"failed", "succeeded"}:
            raise HTTPException(status_code=409, detail="工作仍在處理中")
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
        chart = directory / "work" / "timeline_qa" / chart_name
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
        result = directory / "result.mp4"
        if not result.exists():
            raise HTTPException(status_code=404, detail="找不到成片")
        return FileResponse(result, media_type="video/mp4", filename=f"auto-amv-{job_id[:8]}.mp4")

    @app.get("/api/jobs/{job_id}/subtitles")
    def download_subtitles(job_id: str) -> FileResponse:
        try:
            record = store.get(job_id)
            directory = store.directory(job_id)
        except (FileNotFoundError, PathSandboxError) as exc:
            raise HTTPException(status_code=404, detail="找不到工作") from exc
        if record.get("status") != "succeeded":
            raise HTTPException(status_code=409, detail="字幕尚未完成")
        sidecar = directory / "result.ass"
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
        lyrics_path = directory / "work" / "lyrics.json"
        if not lyrics_path.exists():
            raise HTTPException(status_code=404, detail="這個工作沒有歌詞")
        import json

        lyrics = json.loads(lyrics_path.read_text(encoding="utf-8"))
        audio_name = record["inputs"]["audio"]
        try:
            rewrite_subtitles(
                work_dir=directory / "work" / "render",
                output_path=directory / "result.mp4",
                audio_path=directory / "input" / audio_name,
                lyrics=lyrics,
                config=settings.pipeline_config(),
                font_size=payload.size,
                margin=payload.margin,
                burn=payload.burn,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        result = dict(record.get("result") or {})
        result["subtitle_size"] = payload.size
        result["subtitle_margin"] = payload.margin
        result["burn_subtitles"] = payload.burn
        store.update(job_id, result=result)
        return {"ok": True, "size": payload.size, "margin": payload.margin, "burn": payload.burn}

    return app


app = create_app()
