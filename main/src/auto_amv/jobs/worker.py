from __future__ import annotations

import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_amv.api.review import clear_review_backup, restore_review_backup
from auto_amv.core.exports import FILM_EXTS, export_dir, film_path, publish_job_export
from auto_amv.pipeline.render_profile import normalize_render, output_extension
from auto_amv.core.public_errors import public_job_error
from auto_amv.core.resources import apply_thread_limits
from auto_amv.core.runtime_config import (
    apply_job_params,
    apply_pipeline_overlay,
    effective_llm,
    effective_resources,
    load_overlay,
)
from auto_amv.core.settings import Settings
from auto_amv.jobs.store import JobStore
from auto_amv.pipeline.runner import PipelineRunner
from auto_amv.pipeline.styles import apply_style

logger = logging.getLogger(__name__)


class JobWorker:
    def __init__(self, settings: Settings, store: JobStore):
        self.settings = settings
        self.store = store
        self.base_config = settings.pipeline_config()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amv-job")
        self._active: set[str] = set()
        self._lock = threading.Lock()
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None

    def start(self) -> None:
        if self.settings.recover_jobs:
            self.recover(startup=True)
            if self._watch_thread is None:
                self._watch_thread = threading.Thread(target=self._watch, name="amv-job-watch", daemon=True)
                self._watch_thread.start()

    def recover(self, startup: bool = False) -> None:
        if not self.settings.recover_jobs:
            return
        for record in self.store.list_jobs(limit=200):
            status = record.get("status")
            job_id = str(record.get("id") or "")
            if not job_id:
                continue
            with self._lock:
                active = job_id in self._active
            if active:
                continue
            if startup and status == "uploading":
                self.store.update(
                    job_id,
                    status="failed",
                    message="上傳中斷",
                    error="後端重新啟動時素材還沒送完，請重新選擇後再送出。",
                )
            elif status in {"queued", "running"}:
                self.store.update(job_id, status="queued", message="後端重新連線，繼續處理", error=None)
                self.submit(job_id)

    def submit(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._active:
                return
            self._active.add(job_id)
        self.executor.submit(self._run_guard, job_id)

    def _watch(self) -> None:
        while not self._watch_stop.wait(15):
            try:
                self.recover()
            except Exception:
                logger.exception("job recovery watch failed")

    def _run_guard(self, job_id: str) -> None:
        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(job_id, stop), daemon=True)
        heartbeat.start()
        try:
            self._run(job_id)
        finally:
            stop.set()
            with self._lock:
                self._active.discard(job_id)

    def _heartbeat(self, job_id: str, stop: threading.Event) -> None:
        while not stop.wait(5):
            try:
                record = self.store.get(job_id)
            except FileNotFoundError:
                return
            if record.get("status") != "running":
                return
            self.store.touch(job_id)

    def _run(self, job_id: str) -> None:
        directory = self.store.directory(job_id)
        record = self.store.get(job_id)
        if (record.get("inputs") or {}).get("review_render"):
            self._run_review_render(job_id, record)
            return
        videos = [directory / "input" / name for name in record["inputs"]["videos"]]
        audio = directory / "input" / record["inputs"]["audio"]
        lyrics_name = record["inputs"].get("lyrics")
        lyrics_path = directory / "input" / lyrics_name if lyrics_name else None
        export_directory = export_dir(self.settings.exports_dir, job_id)
        export_directory.mkdir(parents=True, exist_ok=True)
        output_path = export_directory / "film.mp4"

        def progress(percent: int, message: str) -> None:
            self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            self.store.update(job_id, status="running", progress=1, message="開始處理", error=None)
            _ensure_free_disk(self.settings.output_dir, float(self.settings.min_free_gb))
            raw_beats = record["inputs"].get("beats_per_cut")
            beats_per_cut = 0 if raw_beats is None else int(raw_beats)
            style = record["inputs"].get("style") or "balanced"
            overlay = load_overlay(self.settings)
            config = apply_style(apply_pipeline_overlay(self.settings.pipeline_config(), overlay), style, beats_per_cut)
            config = apply_job_params(config, record["inputs"].get("params") or {})
            profile = normalize_render(config.get("render") or {})
            config.setdefault("render", {}).update(profile)
            film_name = f"film.{output_extension(profile)}"
            output_path = export_directory / film_name
            llm = effective_llm(self.settings, overlay)
            resources = effective_resources(self.settings, overlay, sample=True)
            apply_thread_limits(int(resources["worker_threads"]))
            use_character = bool(record["inputs"].get("use_character", True))
            use_vocals = bool(record["inputs"].get("use_vocals", False))
            features = config.get("features") or {}
            config["runtime"] = {
                "models_dir": str(self.settings.models_dir),
                "enable_yolo": bool(self.settings.enable_yolo and use_character),
                "enable_demucs": bool(self.settings.enable_demucs or use_vocals),
                "enable_character": use_character,
                "enable_transnet": bool(features.get("transnet")),
                "enable_beat_this": bool(features.get("beat_this")),
                "enable_songformer": bool(features.get("songformer")),
                "llm_api_key": llm["api_key"],
                "llm_base_url": llm["base_url"],
                "llm_model": llm["model"],
                "llm_director": llm["director_mode"],
                "llm_max_tool_steps": llm["max_tool_steps"],
                "max_videos_per_batch": self.settings.max_videos_per_batch,
                "max_batch_upload_bytes": self.settings.max_batch_upload_bytes,
                "max_batch_duration_sec": self.settings.max_batch_duration_sec,
                "enable_gpu": bool(resources["enable_gpu"]),
                "cpu_threads": int(resources["cpu_threads"]),
                "worker_threads": int(resources["worker_threads"]),
            }
            if not use_character:
                config["editing"]["character_weight"] = 0.0
            runner = PipelineRunner(config)
            result = runner.run(
                video_paths=videos,
                audio_path=audio,
                work_dir=directory / "work",
                output_path=output_path,
                allowed_roots=[directory, export_directory],
                progress=progress,
                lyrics_path=Path(lyrics_path) if lyrics_path else None,
            )
            published = publish_job_export(
                directory,
                export_directory,
                {
                    "bpm": result["rhythm"].get("bpm"),
                    "style": style,
                    "clip_count": result["plan"].get("clip_count"),
                    "duration": result["rhythm"].get("duration"),
                },
            )
            pace = result["rhythm"].get("edit_pace") or {}
            self.store.update(
                job_id,
                status="succeeded",
                progress=100,
                message="完成",
                result={
                    "output": film_name,
                    "export_dir": f"exports/{job_id}",
                    "bpm": result["rhythm"].get("bpm"),
                    "hold_beats": pace.get("hold_beats"),
                    "insert_beats": pace.get("insert_beats"),
                    "hold_target_sec": pace.get("hold_target_sec"),
                    "clip_count": result["plan"].get("clip_count"),
                    "duration": result["rhythm"].get("duration"),
                    "lyric_count": len(result.get("lyrics") or []),
                    "style": style,
                    "has_export": bool(published.get("film")),
                    "analysis_source": result["rhythm"].get("analysis_source"),
                    "vocals_isolated": result["rhythm"].get("vocals_isolated"),
                    "lyric_alignment": result["rhythm"].get("lyric_alignment") or "timed",
                    "beat_source": result["rhythm"].get("beat_source"),
                    "structure_source": result["rhythm"].get("structure_source"),
                    "section_count": len(result["rhythm"].get("sections") or []),
                    "director_source": result["plan"].get("director_source") or "rules",
                    "has_subtitles": bool(result.get("subtitle_path")),
                    "subtitle_size": int((config.get("render") or {}).get("subtitle_size", 56)),
                    "flash_count": ((result.get("timeline_qa") or {}).get("flash_count")),
                    "offbeat_planned": ((result.get("timeline_qa") or {}).get("offbeat_planned")),
                    "missed_cuts": ((result.get("timeline_qa") or {}).get("missed_cuts")),
                    "missed_onsets": ((result.get("timeline_qa") or {}).get("missed_onsets")),
                    "fit_score": ((result.get("refine") or {}).get("total")),
                    "refine_rounds": ((result.get("refine") or {}).get("rounds")),
                },
            )
        except Exception as exc:
            if _interrupted_by_shutdown(exc):
                logger.warning("job %s interrupted by backend shutdown", job_id)
                self.store.update(job_id, status="running", message="後端重新啟動，等待繼續處理")
                return
            logger.exception("job %s failed", job_id)
            self.store.update(
                job_id,
                status="failed",
                message="處理失敗",
                error=public_job_error(exc),
            )
            (directory / "error.log").write_text(str(exc), encoding="utf-8")

    def _job_config(self, record: dict) -> tuple[dict, str]:
        raw_beats = record["inputs"].get("beats_per_cut")
        beats_per_cut = 0 if raw_beats is None else int(raw_beats)
        style = record["inputs"].get("style") or "balanced"
        overlay = load_overlay(self.settings)
        config = apply_style(apply_pipeline_overlay(self.settings.pipeline_config(), overlay), style, beats_per_cut)
        config = apply_job_params(config, record["inputs"].get("params") or {})
        profile = normalize_render(config.get("render") or {})
        config.setdefault("render", {}).update(profile)
        llm = effective_llm(self.settings, overlay)
        resources = effective_resources(self.settings, overlay, sample=True)
        apply_thread_limits(int(resources["worker_threads"]))
        use_character = bool(record["inputs"].get("use_character", True))
        use_vocals = bool(record["inputs"].get("use_vocals", False))
        features = config.get("features") or {}
        config["runtime"] = {
            "models_dir": str(self.settings.models_dir),
            "enable_yolo": bool(self.settings.enable_yolo and use_character),
            "enable_demucs": bool(self.settings.enable_demucs or use_vocals),
            "enable_character": use_character,
            "enable_transnet": bool(features.get("transnet")),
            "enable_beat_this": bool(features.get("beat_this")),
            "enable_songformer": bool(features.get("songformer")),
            "llm_api_key": llm["api_key"],
            "llm_base_url": llm["base_url"],
            "llm_model": llm["model"],
            "llm_director": llm["director_mode"],
            "llm_max_tool_steps": llm["max_tool_steps"],
            "max_videos_per_batch": self.settings.max_videos_per_batch,
            "max_batch_upload_bytes": self.settings.max_batch_upload_bytes,
            "max_batch_duration_sec": self.settings.max_batch_duration_sec,
            "enable_gpu": bool(resources["enable_gpu"]),
            "cpu_threads": int(resources["cpu_threads"]),
            "worker_threads": int(resources["worker_threads"]),
        }
        if not use_character:
            config["editing"]["character_weight"] = 0.0
        return config, style

    def _run_review_render(self, job_id: str, record: dict) -> None:
        directory = self.store.directory(job_id)
        audio = directory / "input" / record["inputs"]["audio"]
        export_directory = export_dir(self.settings.exports_dir, job_id)
        export_directory.mkdir(parents=True, exist_ok=True)
        previous_result = dict(record.get("result") or {})
        previous_film = None
        try:
            previous_film = film_path(directory, export_directory)
            if not previous_film.exists():
                previous_film = None
        except Exception:
            previous_film = None
        temp_path = None

        def progress(percent: int, message: str) -> None:
            self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            self.store.update(job_id, status="running", progress=1, message="開始重渲染", error=None)
            _ensure_free_disk(self.settings.output_dir, float(self.settings.min_free_gb))
            config, style = self._job_config(record)
            film_name = f"film.{output_extension(normalize_render(config.get('render') or {}))}"
            output_path = export_directory / film_name
            temp_path = export_directory / f"film.reviewing.{output_extension(normalize_render(config.get('render') or {}))}"
            if temp_path.exists():
                temp_path.unlink()
            runner = PipelineRunner(config)
            result = runner.render_existing(
                audio_path=audio,
                work_dir=directory / "work",
                output_path=temp_path,
                allowed_roots=[directory, export_directory],
                progress=progress,
            )
            os.replace(temp_path, output_path)
            for ext in FILM_EXTS:
                leftover = export_directory / f"film.{ext}"
                if leftover.exists() and leftover != output_path:
                    leftover.unlink()
            sidecar_temp = temp_path.with_suffix(".ass")
            sidecar = output_path.with_suffix(".ass")
            if sidecar_temp.exists():
                os.replace(sidecar_temp, sidecar)
            published = publish_job_export(
                directory,
                export_directory,
                {
                    "bpm": result["rhythm"].get("bpm"),
                    "style": style,
                    "clip_count": result["plan"].get("clip_count"),
                    "duration": result["rhythm"].get("duration"),
                },
            )
            pace = result["rhythm"].get("edit_pace") or {}
            inputs = dict(record.get("inputs") or {})
            inputs["review_render"] = False
            clear_review_backup(directory)
            self.store.update(
                job_id,
                status="succeeded",
                progress=100,
                message="重渲染完成",
                error=None,
                inputs=inputs,
                result={
                    **previous_result,
                    "output": film_name,
                    "export_dir": f"exports/{job_id}",
                    "bpm": result["rhythm"].get("bpm"),
                    "hold_beats": pace.get("hold_beats") or previous_result.get("hold_beats"),
                    "insert_beats": pace.get("insert_beats") or previous_result.get("insert_beats"),
                    "hold_target_sec": pace.get("hold_target_sec") or previous_result.get("hold_target_sec"),
                    "clip_count": result["plan"].get("clip_count"),
                    "duration": result["rhythm"].get("duration"),
                    "lyric_count": len(result.get("lyrics") or []),
                    "style": style,
                    "has_export": bool(published.get("film")),
                    "has_subtitles": bool(result.get("subtitle_path")),
                    "flash_count": ((result.get("timeline_qa") or {}).get("flash_count")),
                    "offbeat_planned": ((result.get("timeline_qa") or {}).get("offbeat_planned")),
                    "missed_cuts": ((result.get("timeline_qa") or {}).get("missed_cuts")),
                    "missed_onsets": ((result.get("timeline_qa") or {}).get("missed_onsets")),
                },
            )
        except Exception as exc:
            if _interrupted_by_shutdown(exc):
                logger.warning("review render %s interrupted by backend shutdown", job_id)
                self.store.update(job_id, status="running", message="後端重新啟動，等待繼續處理")
                return
            logger.exception("review render %s failed", job_id)
            restore_review_backup(directory)
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)
            inputs = dict(record.get("inputs") or {})
            inputs["review_render"] = False
            kept = previous_film is not None and previous_film.exists()
            self.store.update(
                job_id,
                status="succeeded" if kept else "failed",
                progress=100 if kept else record.get("progress") or 0,
                message="重渲染失敗，已保留上一份成片" if kept else "重渲染失敗",
                error=public_job_error(exc),
                inputs=inputs,
                result=previous_result if kept else None,
            )
            (directory / "error.log").write_text(str(exc), encoding="utf-8")


def _ensure_free_disk(path: Path, min_free_gb: float) -> None:
    needed = max(0.0, float(min_free_gb or 0.0))
    if needed <= 0:
        return
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(path).free / (1024 ** 3)
    if free_gb < needed:
        raise RuntimeError("not enough disk space")


def _interrupted_by_shutdown(exc: BaseException) -> bool:
    text = str(exc or "").lower()
    return "interpreter shutdown" in text or "cannot schedule new futures" in text
