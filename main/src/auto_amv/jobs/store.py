from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auto_amv.core.portable import read_text, replace_file
from auto_amv.core.paths import job_dir, new_id

_READ_ATTEMPTS = 8


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, jobs_root: Path):
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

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
        last_error: Exception | None = None
        for attempt in range(_READ_ATTEMPTS):
            try:
                with self._lock:
                    if not path.exists():
                        raise FileNotFoundError(job_id)
                    return self._read_record(path)
            except json.JSONDecodeError as exc:
                last_error = exc
                time.sleep(min(0.04, 0.008 * (attempt + 1)))
        if last_error is not None:
            raise last_error
        raise FileNotFoundError(job_id)

    def update(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get(job_id)
            record.update(fields)
            record["updated_at"] = _now()
            self._write(job_dir(self.jobs_root, job_id), record)
            return record

    def touch(self, job_id: str) -> None:
        with self._lock:
            record = self.get(job_id)
            if record.get("status") != "running":
                return
            record["updated_at"] = _now()
            self._write(job_dir(self.jobs_root, job_id), record)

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
                records.append(self._read_with_retry(path))
            except (OSError, json.JSONDecodeError, FileNotFoundError):
                continue
        records.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return records[:limit]

    def _read_with_retry(self, path: Path) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(_READ_ATTEMPTS):
            try:
                with self._lock:
                    return self._read_record(path)
            except json.JSONDecodeError as exc:
                last_error = exc
                time.sleep(min(0.04, 0.008 * (attempt + 1)))
        if last_error is not None:
            raise last_error
        raise FileNotFoundError(path)

    def _read_record(self, path: Path) -> dict[str, Any]:
        text = read_text(path)
        if not text.strip():
            raise json.JSONDecodeError("empty job.json", text, 0)
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise json.JSONDecodeError("job.json must be an object", text, 0)
        return payload

    def _write(self, directory: Path, record: dict[str, Any]) -> None:
        path = directory / "job.json"
        tmp = directory / f".job.{os.getpid()}.{threading.get_ident()}.json.tmp"
        payload = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            replace_file(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
