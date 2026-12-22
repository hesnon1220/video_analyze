from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from auto_amv import __version__
from auto_amv.api.uploads import save_upload
from auto_amv.core.logging import setup_logging
from auto_amv.core.media_types import AUDIO_EXTENSIONS, LYRICS_EXTENSIONS, VIDEO_EXTENSIONS
from auto_amv.core.paths import PathSandboxError
from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker
from auto_amv.pipeline.probe import MediaProbeError, run_command
from auto_amv.pipeline.styles import STYLE_PRESETS, normalize_style

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(settings.logs_dir, settings.log_level)

    store = JobStore(settings.jobs_dir)
    worker = JobWorker(settings, store)
    app = FastAPI(title="自動剪歌姬", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        ffmpeg_ok = True
        try:
            run_command(["ffmpeg", "-version"], timeout=10)
        except MediaProbeError:
            ffmpeg_ok = False
        return {"status": "ok", "version": __version__, "ffmpeg": ffmpeg_ok}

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
        beats_per_cut: int = Form(4),
        style: str = Form("balanced"),
    ) -> dict[str, object]:
        if not videos:
            raise HTTPException(status_code=400, detail="至少需要一部影片")
        if beats_per_cut < 1 or beats_per_cut > 16:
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
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        store.update(
            job_id,
            inputs={
                "videos": saved_videos,
                "audio": audio_path.name,
                "lyrics": lyrics_name,
                "beats_per_cut": beats_per_cut,
                "style": style_id,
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

    return app


app = create_app()
