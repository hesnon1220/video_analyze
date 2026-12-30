from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from auto_amv.core.portable import read_text, replace_file
from auto_amv.core.paths import PathSandboxError, ensure_within

LOCK = threading.RLock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    for attempt in range(5):
        try:
            return json.loads(read_text(path))
        except FileNotFoundError:
            return default
        except json.JSONDecodeError:
            if attempt == 4:
                return default
            time.sleep(0.01)
    return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def safe_file(root: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise PathSandboxError("invalid file name")
    if "/" in name or "\\" in name or "\x00" in name:
        raise PathSandboxError("invalid file name")
    return ensure_within(root / name, root)


def link_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("target file already exists")
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


@contextmanager
def transaction(paths: list[Path]):
    unique = list(dict.fromkeys(paths))
    snapshot = {path: path.read_bytes() if path.exists() else None for path in unique}
    try:
        yield
    except BaseException:
        for path, content in snapshot.items():
            if content is None:
                path.unlink(missing_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.rollback")
                try:
                    tmp.write_bytes(content)
                    replace_file(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        raise


_SECRET = re.compile(r"(api[_-]?key|access[_-]?token|password|secret|authorization)", re.I)
_ABS_PATH = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>]*|\\\\[^\s\"'<>]+|"
    r"(?<![A-Za-z0-9:/])/?(?:app|home|Users|tmp|var|mnt|opt|root|data|output|srv|etc)/[^\s\"'<>]*)"
)
_PATH_KEYS = {
    "path",
    "video_path",
    "audio_path",
    "output_path",
    "subtitle_path",
    "models_dir",
    "work_dir",
    "source_job",
}


def strip_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: strip_secrets(item) for key, item in value.items() if not _SECRET.search(str(key))}
    if isinstance(value, list):
        return [strip_secrets(item) for item in value]
    return value


def public_data(value: Any, roots: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = str(key)
            if name in _PATH_KEYS or _SECRET.search(name) or name.startswith("_"):
                continue
            result[key] = public_data(item, roots)
        return result
    if isinstance(value, list):
        return [public_data(item, roots) for item in value]
    if isinstance(value, str):
        text = value
        for root in roots:
            if root and len(root) > 1:
                text = text.replace(root, "")
        if text.startswith("/api/"):
            return text
        return _ABS_PATH.sub(lambda match: "[path]", text)
    return value
