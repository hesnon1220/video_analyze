from __future__ import annotations

import copy
import logging
from concurrent.futures import ThreadPoolExecutor

from auto_amv.core.settings import Settings
from auto_amv.jobs.store import JobStore
from auto_amv.pipeline.runner import PipelineRunner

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
        output_path = directory / "result.mp4"

        def progress(percent: int, message: str) -> None:
            self.store.update(job_id, status="running", progress=percent, message=message)

        try:
            self.store.update(job_id, status="running", progress=1, message="開始處理")
            config = copy.deepcopy(self.base_config)
            beats_per_cut = int(record["inputs"].get("beats_per_cut") or 4)
            config.setdefault("rhythm", {})["beats_per_cut"] = beats_per_cut
            runner = PipelineRunner(config)
            result = runner.run(
                video_paths=videos,
                audio_path=audio,
                work_dir=directory / "work",
                output_path=output_path,
                allowed_roots=[directory],
                progress=progress,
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
                },
            )
        except Exception as exc:
            logger.exception("job %s failed", job_id)
            self.store.update(
                job_id,
                status="failed",
                message="處理失敗",
                error="剪輯失敗，請檢查素材格式與長度後重試。",
            )
            (directory / "error.log").write_text(str(exc), encoding="utf-8")
