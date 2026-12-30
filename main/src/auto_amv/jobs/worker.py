from __future__ import annotations

import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_amv.core import machine
from auto_amv.core.portable import replace_file
from auto_amv.api.analysis import load_analysis_notes
from auto_amv.api.review import clear_review_backup, restore_review_backup
from auto_amv.core.exports import FILM_EXTS, export_dir, film_path, publish_job_export
from auto_amv.pipeline.subtitles import output_mode
from auto_amv.pipeline.render_profile import normalize_render, output_extension
from auto_amv.core import error_report
from auto_amv.core.public_errors import public_job_error
from auto_amv.core.resources import apply_thread_limits
from auto_amv.core.runtime_config import (
    apply_job_params,
    apply_pipeline_overlay,
    effective_features,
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
            machine.count_crash()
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
            elif status in {"queued", "running"} and record.get("project_id") and (
                self.store.directory(job_id) / "cancel.requested"
            ).exists():
                # Cancelled before the backend stopped.
                self._finish_cancelled(job_id, record)
            elif status in {"queued", "running"} and startup and machine.crashed_repeatedly(job_id):
                self._abandon(job_id, record)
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
        guard = machine.active_guard()
        try:
            if guard is None:
                self._run(job_id)
            else:
                from auto_amv.core.cancellation import guard_scope

                machine.mark_running(job_id)
                try:
                    with guard.working(), guard_scope():
                        self._run(job_id)
                finally:
                    machine.mark_stopped()
        except Exception as exc:
            if not _interrupted_by_shutdown(exc):
                error_report.report_exception(exc, "job worker")
            raise
        finally:
            stop.set()
            with self._lock:
                self._active.discard(job_id)

    def _abandon(self, job_id: str, record: dict) -> None:
        message = "程式在處理這份工作時連續異常結束，已停止自動繼續。確認電腦狀況後可再手動開始。"
        error_report.report_problem("RepeatedCrash", f"stopped resuming a job at {int(record.get('progress') or 0)}%",
                                    "job recovery")
        inputs = dict(record.get("inputs") or {})
        if inputs.get("review_render") and record.get("result"):
            directory = self.store.directory(job_id)
            if record.get("project_id"):
                clear_review_backup(directory)
            else:
                restore_review_backup(directory)
            inputs["review_render"] = False
            self.store.update(job_id, status="succeeded", progress=100, message="重渲染失敗，已保留上一份成片",
                              error=message, inputs=inputs,
                              **({"render_pending": True} if record.get("project_id") else {}))
            return
        self.store.update(job_id, status="failed", message="處理失敗", error=message)

    def _check_space(self, record: dict, directory: Path, render: bool = True) -> None:
        guard = machine.active_guard()
        if guard is None:
            _ensure_free_disk(self.settings.output_dir, float(self.settings.min_free_gb))
            return
        from auto_amv.pipeline.probe import MediaProbeError, probe_media

        inputs = record.get("inputs") or {}
        folder = directory / "input"
        try:
            duration = float(probe_media(folder / str(inputs.get("audio") or ""))["duration"])
        except (MediaProbeError, ValueError):
            duration = 300.0
        size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) if folder.is_dir() else 0
        profile = normalize_render(self._job_config(record)[0].get("render") or {})
        guard.check_start(machine.estimate_disk(duration, profile, size, analyze_only=not render))

    def _heartbeat(self, job_id: str, stop: threading.Event) -> None:
        while not stop.wait(5):
            try:
                record = self.store.get(job_id)
            except FileNotFoundError:
                return
            if record.get("status") != "running":
                return
            self.store.touch(job_id)

    def cancel(self, job_id: str) -> dict:
        directory = self.store.directory(job_id)
        with self.store._lock:
            record = self.store.get(job_id)
            status = record.get("status")
            if status not in {"queued", "running", "uploading"}:
                return record
            (directory / "cancel.requested").write_text("1", encoding="utf-8")
            if status in {"queued", "uploading"}:
                return self._finish_cancelled(job_id, record)
            return self.store.update(job_id, cancel_requested=True, message="正在取消工作")

    def _finish_cancelled(self, job_id: str, record: dict) -> dict:
        directory = self.store.directory(job_id)
        inputs = dict(self.store.get(job_id).get("inputs") or {})
        previous = dict(record.get("result") or {})
        if inputs.get("review_render"):
            if record.get("project_id"):
                clear_review_backup(directory)
            else:
                restore_review_backup(directory)
            inputs["review_render"] = False
        export_directory = export_dir(self.settings.exports_dir, job_id)
        for temp in export_directory.glob("film.reviewing.*") if export_directory.exists() else []:
            temp.unlink(missing_ok=True)
        kept = film_path(directory, export_directory).exists()
        analyzed = bool(record.get("analysis_completed"))
        if kept and previous:
            status = "succeeded"
        elif analyzed and (directory / "work" / "scenes.json").exists():
            status = "succeeded"
        else:
            status = "cancelled"
        (directory / "cancel.requested").unlink(missing_ok=True)
        return self.store.update(
            job_id,
            status=status,
            message="工作已取消",
            error=None,
            cancelled=True,
            cancel_requested=False,
            inputs=inputs,
            result=record.get("result") if status == "succeeded" else None,
        )

    def _run(self, job_id: str) -> None:
        from auto_amv.core.cancellation import JobCancelled, cancellation_scope

        directory = self.store.directory(job_id)
        try:
            record = self.store.get(job_id)
        except FileNotFoundError:
            return
        if not record.get("project_id"):
            self._run_job(job_id)
            return
        if record.get("status") == "cancelled" or (
            record.get("cancelled") and record.get("status") not in {"queued", "running"}
        ):
            return
        with cancellation_scope(directory / "cancel.requested"):
            try:
                with self.store._lock:
                    current = self.store.get(job_id)
                    if current.get("status") not in {"queued", "running"}:
                        return
                    self.store.update(job_id, status="running")
                self._run_job(job_id)
            except JobCancelled:
                self._finish_cancelled(job_id, record)

    def _project_config(self, job_id: str) -> Optional[dict]:
        from auto_amv.core.project_settings import job_snapshot

        return job_snapshot(self.store.directory(job_id))

    def _run_job(self, job_id: str) -> None:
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
            from auto_amv.core.cancellation import check_cancelled

            # Under the lock, so a report cannot overwrite a cancellation that just arrived.
            with self.store._lock:
                check_cancelled()
                self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            self.store.update(job_id, status="running", progress=1, message="開始處理", error=None,
                              render_only=False)
            self._check_space(record, directory, render=record.get("run_mode") != "analyze")
            raw_beats = record["inputs"].get("beats_per_cut")
            beats_per_cut = 0 if raw_beats is None else int(raw_beats)
            style = record["inputs"].get("style") or "balanced"
            overlay = load_overlay(self.settings)
            snapshot = self._project_config(job_id) if record.get("project_id") else None
            if snapshot is not None:
                from auto_amv.core.project_settings import build_project_config

                config = build_project_config(
                    snapshot, style, record["inputs"], features=effective_features(self.settings, overlay)
                )
            else:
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
            if record.get("project_id"):
                config["runtime"]["project_job"] = True
                config["runtime"]["analysis_only"] = record.get("run_mode") == "analyze"
                config["runtime"]["continue_project"] = record.get("run_mode") == "continue"
            config["runtime"]["audio_original_name"] = str(record["inputs"].get("audio_original_name") or "")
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
            notes = load_analysis_notes(directory / "work")
            if not notes and record.get("run_mode") == "continue":
                notes = list((record.get("result") or {}).get("analysis_notes") or [])
            if result.get("analysis_only"):
                self.store.update(
                    job_id,
                    status="succeeded",
                    progress=100,
                    message="素材分析完成，請調整素材後繼續",
                    error=None,
                    analysis_only=True,
                    analysis_completed=True,
                    phase="analyzed",
                    result={
                        "analysis_only": True,
                        "has_export": False,
                        "bpm": result["rhythm"].get("bpm"),
                        "duration": result["rhythm"].get("duration"),
                        "style": style,
                        "clip_count": 0,
                        "lyric_count": len(result.get("lyrics") or []),
                        "analysis_notes": notes,
                    },
                )
                return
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
            extra = {}
            if record.get("project_id"):
                extra = {
                    "analysis_only": False,
                    "analysis_completed": True,
                    "phase": "rendered",
                    "render_pending": False,
                }
            self.store.update(
                job_id,
                **extra,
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
                    "burn_subtitles": output_mode(config.get("render") or {}) == "burn",
                    "subtitle_output": output_mode(config.get("render") or {}),
                    "subtitle_size": int((config.get("render") or {}).get("subtitle_size", 56)),
                    "flash_count": ((result.get("timeline_qa") or {}).get("flash_count")),
                    "offbeat_planned": ((result.get("timeline_qa") or {}).get("offbeat_planned")),
                    "missed_cuts": ((result.get("timeline_qa") or {}).get("missed_cuts")),
                    "missed_onsets": ((result.get("timeline_qa") or {}).get("missed_onsets")),
                    "fit_score": ((result.get("refine") or {}).get("total")),
                    "refine_rounds": ((result.get("refine") or {}).get("rounds")),
                    "analysis_notes": notes,
                },
            )
        except (Exception, machine.ResourceInterrupt) as caught:
            exc = _as_stop(caught, directory)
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
        snapshot = self._project_config(str(record["id"])) if record.get("project_id") else None
        if snapshot is not None:
            from auto_amv.core.project_settings import build_project_config

            config = build_project_config(
                snapshot, style, record["inputs"], features=effective_features(self.settings, overlay)
            )
        else:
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
            from auto_amv.core.cancellation import check_cancelled

            # Under the lock, so a report cannot overwrite a cancellation that just arrived.
            with self.store._lock:
                check_cancelled()
                self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            # render_only outlives inputs.review_render, so a cancelled render keeps its own steps.
            self.store.update(job_id, status="running", progress=1, message="依已保存的素材與畫面切點重新剪切", error=None,
                              render_only=True)
            self._check_space(record, directory)
            config, style = self._job_config(record)
            if record.get("project_id"):
                config["runtime"]["project_job"] = True
            film_name = f"film.{output_extension(normalize_render(config.get('render') or {}))}"
            output_path = export_directory / film_name
            temp_path = export_directory / f"film.reviewing.{output_extension(normalize_render(config.get('render') or {}))}"
            if temp_path.exists():
                temp_path.unlink()
            if record.get("project_id"):
                from auto_amv.core.project_io import LOCK
                from auto_amv.pipeline.draft_edit import save_resolved

                with LOCK:
                    save_resolved(directory, config)
            from auto_amv.core.project_io import LOCK
            from auto_amv.pipeline.draft_edit import save_resolved
            from auto_amv.pipeline.rerender_edit import prepare_rerender
            from auto_amv.pipeline.scene_refresh import refresh_used_scenes

            if refresh_used_scenes(directory, config, progress=progress):
                with LOCK:
                    save_resolved(directory, config)
            rerender_plan = prepare_rerender(directory, config, progress=progress)
            for _ in range(3):
                if not refresh_used_scenes(directory, config, progress=progress):
                    break
                with LOCK:
                    save_resolved(directory, config)
            from auto_amv.core.project_io import read_json

            rerender_plan = read_json(directory / "work" / "edit_decision.json", {}) or rerender_plan
            runner = PipelineRunner(config)
            result = runner.render_existing(
                audio_path=audio,
                work_dir=directory / "work",
                output_path=temp_path,
                allowed_roots=[directory, export_directory],
                progress=progress,
            )
            replace_file(temp_path, output_path)
            for ext in FILM_EXTS:
                leftover = export_directory / f"film.{ext}"
                if leftover.exists() and leftover != output_path:
                    leftover.unlink()
            sidecar_temp = temp_path.with_suffix(".ass")
            sidecar = output_path.with_suffix(".ass")
            if sidecar_temp.exists():
                replace_file(sidecar_temp, sidecar)
            elif not result.get("lyrics"):
                for stale in (sidecar, export_directory / "lyrics.ass", directory / "result.ass"):
                    stale.unlink(missing_ok=True)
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
            from auto_amv.pipeline.rerender_edit import finish_rerender

            finish_rerender(directory, job_id)
            pace = result["rhythm"].get("edit_pace") or {}
            inputs = dict(record.get("inputs") or {})
            inputs["review_render"] = False
            clear_review_backup(directory)
            extra = {}
            if record.get("project_id"):
                extra = {
                    "analysis_only": False,
                    "phase": "rendered",
                    "render_pending": False,
                }
            self.store.update(
                job_id,
                **extra,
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
                    "burn_subtitles": output_mode(config.get("render") or {}) == "burn",
                    "subtitle_output": output_mode(config.get("render") or {}),
                    "director_source": rerender_plan.get("director_source") or previous_result.get("director_source") or "rules",
                    "flash_count": ((result.get("timeline_qa") or {}).get("flash_count")),
                    "offbeat_planned": ((result.get("timeline_qa") or {}).get("offbeat_planned")),
                    "missed_cuts": ((result.get("timeline_qa") or {}).get("missed_cuts")),
                    "missed_onsets": ((result.get("timeline_qa") or {}).get("missed_onsets")),
                    "analysis_notes": load_analysis_notes(directory / "work")
                    or previous_result.get("analysis_notes")
                    or [],
                },
            )
        except (Exception, machine.ResourceInterrupt) as caught:
            exc = _as_stop(caught, directory)
            if _interrupted_by_shutdown(exc):
                logger.warning("review render %s interrupted by backend shutdown", job_id)
                self.store.update(job_id, status="running", message="後端重新啟動，等待繼續處理")
                return
            logger.exception("review render %s failed", job_id)
            if record.get("project_id"):
                # The previous film remains available; keep the user's edits for another render.
                clear_review_backup(directory)
            else:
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
                **({"render_pending": True} if record.get("project_id") else {}),
            )
            (directory / "error.log").write_text(str(exc), encoding="utf-8")


def _as_stop(exc: BaseException, directory: Path) -> BaseException:
    """Report the resource problem even when the pipeline wrapped it, and free its scratch space."""
    reason = machine.stop_reason()
    if not reason and not isinstance(exc, machine.ResourceInterrupt):
        return exc
    from auto_amv.pipeline.composer import cleanup_render_intermediates

    try:
        cleanup_render_intermediates(directory / "work" / "render")
    except OSError:
        pass
    return machine.ResourceStop(reason or str(exc))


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
