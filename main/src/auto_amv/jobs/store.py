from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auto_amv.core.paths import job_dir, new_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, jobs_root: Path):
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def create(self) -> dict[str, Any]:
        job_id = new_id()
        directory = job_dir(self.jobs_root, job_id)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "input").mkdir(exist_ok=True)
        (directory / "work").mkdir(exist_ok=True)
        record = {
            "id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "已建立工作",
            "created_at": _now(),
            "updated_at": _now(),
            "error": None,
            "result": None,
            "inputs": {
                "videos": [],
                "audio": None,
                "lyrics": None,
                "beats_per_cut": 0,
                "style": "balanced",
                "use_character": True,
                "use_vocals": False,
            },
        }
        self._write(directory, record)
        return record

    def get(self, job_id: str) -> dict[str, Any]:
        directory = job_dir(self.jobs_root, job_id)
        path = directory / "job.json"
        if not path.exists():
            raise FileNotFoundError(job_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get(job_id)
            record.update(fields)
            record["updated_at"] = _now()
            self._write(job_dir(self.jobs_root, job_id), record)
            return record

    def directory(self, job_id: str) -> Path:
        return job_dir(self.jobs_root, job_id)

    def count_active(self) -> int:
        active = 0
        for record in self.list_jobs(limit=200):
            if record.get("status") in {"uploading", "queued", "running"}:
                active += 1
        return active

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        records = []
        for path in self.jobs_root.glob("*/job.json"):
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        records.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return records[:limit]

    def _write(self, directory: Path, record: dict[str, Any]) -> None:
        path = directory / "job.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
