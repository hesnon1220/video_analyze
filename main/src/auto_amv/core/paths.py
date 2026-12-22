from __future__ import annotations

import re
import uuid
from pathlib import Path

SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class PathSandboxError(ValueError):
    """Raised when a path escapes the allowed root."""


def new_id() -> str:
    return uuid.uuid4().hex


def sanitize_filename(name: str, default: str = "upload.bin") -> str:
    raw = Path(name or default).name
    cleaned = SAFE_NAME.sub("_", raw).strip("._")
    return cleaned or default


def ensure_within(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PathSandboxError(f"path escapes sandbox: {path}") from exc
    return resolved


def job_dir(jobs_root: Path, job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise PathSandboxError("invalid job id")
    return ensure_within(jobs_root / job_id, jobs_root)
