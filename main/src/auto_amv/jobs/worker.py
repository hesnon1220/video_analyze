from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_amv.core.public_errors import public_job_error
from auto_amv.core.runtime_config import apply_job_params, apply_pipeline_overlay, effective_llm, load_overlay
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

    def submit(self, job_id: str) -> None:
        self.executor.submit(self._run, job_id)

    def _run(self, job_id: str) -> None:
        directory = self.store.directory(job_id)
        record = self.store.get(job_id)
        videos = [directory / "input" / name for name in record["inputs"]["videos"]]
        audio = directory / "input" / record["inputs"]["audio"]
        lyrics_name = record["inputs"].get("lyrics")
        lyrics_path = directory / "input" / lyrics_name if lyrics_name else None
        output_path = directory / "result.mp4"

        def progress(percent: int, message: str) -> None:
            self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            self.store.update(job_id, status="running", progress=1, message="開始處理", error=None)
            raw_beats = record["inputs"].get("beats_per_cut")
            beats_per_cut = 0 if raw_beats is None else int(raw_beats)
            style = record["inputs"].get("style") or "balanced"
            overlay = load_overlay(self.settings)
            config = apply_style(apply_pipeline_overlay(self.settings.pipeline_config(), overlay), style, beats_per_cut)
            config = apply_job_params(config, record["inputs"].get("params") or {})
            llm = effective_llm(self.settings, overlay)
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
            }
            if not use_character:
                config["editing"]["character_weight"] = 0.0
            runner = PipelineRunner(config)
            result = runner.run(
                video_paths=videos,
                audio_path=audio,
                work_dir=directory / "work",
                output_path=output_path,
                allowed_roots=[directory],
                progress=progress,
                lyrics_path=Path(lyrics_path) if lyrics_path else None,
            )
            self.store.update(
                job_id,
                status="succeeded",
                progress=100,
                message="完成",
                result={
                    "output": "result.mp4",
                    "bpm": result["rhythm"].get("bpm"),
                    "clip_count": result["plan"].get("clip_count"),
                    "duration": result["rhythm"].get("duration"),
                    "lyric_count": len(result.get("lyrics") or []),
                    "style": style,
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
            logger.exception("job %s failed", job_id)
            self.store.update(
                job_id,
                status="failed",
                message="處理失敗",
                error=public_job_error(exc),
            )
            (directory / "error.log").write_text(str(exc), encoding="utf-8")
