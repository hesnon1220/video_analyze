"""Keep stored paths valid after the application folder is moved."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from auto_amv.core.portable import read_text, replace_file
from auto_amv.core.project_io import read_json, write_json

logger = logging.getLogger(__name__)
MARKER = ".location.json"
_ABSOLUTE = re.compile(r"^(?:/|[A-Za-z]:[\\/]|\\\\)")
_STORED = re.compile(r"^(.+?)[\\/](?:jobs|exports|projects)[\\/][a-f0-9]{32}(?:[\\/]|$)")


def _is_windows(path: str) -> bool:
    return bool(re.match(r"^(?:[A-Za-z]:|\\\\)", path))


def _norm(path: str) -> str:
    return path.replace("\\", "/").rstrip("/") if _is_windows(path) else path.rstrip("/")


class _Mapping:
    def __init__(self, old: str, new: Path):
        self.old = _norm(old)
        self.windows = _is_windows(old)
        self.new = Path(new)

    def apply(self, value: str) -> Optional[str]:
        text = _norm(value)
        head = text[:len(self.old)]
        if (head.lower() != self.old.lower()) if self.windows else (head != self.old):
            return None
        rest = text[len(self.old):]
        if rest and not rest.startswith("/"):
            return None
        parts = [part for part in rest.split("/") if part]
        if ".." in parts:
            return None
        return str(self.new.joinpath(*parts))


def _walk(value: Any, change: Callable[[str], str]) -> Any:
    if isinstance(value, dict):
        return {change(key): _walk(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk(item, change) for item in value]
    if isinstance(value, str) and _ABSOLUTE.match(value):
        return change(value)
    return value


def _json_files(output_dir: Path):
    for root, _dirs, files in os.walk(output_dir):
        folder = Path(root)
        if folder == output_dir or "input" in folder.relative_to(output_dir).parts[2:3]:
            continue
        for name in files:
            if name.endswith(".json"):
                yield folder / name


def _discover(output_dir: Path) -> set[str]:
    """Find earlier locations when no marker was recorded."""
    found: set[str] = set()

    def look(value: str) -> str:
        match = _STORED.match(value)
        if match:
            found.add(match.group(1))
        return value

    for pattern in ("jobs/*/job.json", "jobs/*/work/edit_decision.json", "jobs/*/work/scenes.json"):
        for path in output_dir.glob(pattern):
            _walk(read_json(path), look)
    return found


def relocate_data(output_dir: Path, models_dir: Path) -> int:
    """Rewrite paths recorded under an earlier location. Returns the number of files changed."""
    output_dir, models_dir = Path(output_dir), Path(models_dir)
    marker = output_dir / MARKER
    current = {"output": str(output_dir), "models": str(models_dir)}
    saved = read_json(marker)
    if saved == current:
        return 0

    mappings: list[_Mapping] = []
    if isinstance(saved, dict) and saved.get("output"):
        pairs = [(str(saved["output"]), output_dir)]
        if saved.get("models"):
            pairs.append((str(saved["models"]), models_dir))
    else:
        pairs = [(old, output_dir) for old in _discover(output_dir)]
    for old, new in pairs:
        if old != str(new) and _norm(old):
            mappings.append(_Mapping(old, new))
    mappings.sort(key=lambda item: len(item.old), reverse=True)

    changed = 0
    if mappings:
        # After an interrupted move into a subfolder, leave finished paths alone.
        settled = [_Mapping(str(m.new), m.new) for m in mappings if m.apply(str(m.new)) is not None]

        def change(value: str) -> str:
            if not _ABSOLUTE.match(value):
                return value
            if any(item.apply(value) is not None for item in settled):
                return value
            for mapping in mappings:
                moved = mapping.apply(value)
                if moved is not None:
                    return moved
            return value

        for path in _json_files(output_dir):
            try:
                text = read_text(path)
                payload = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            updated = _walk(payload, change)
            if updated == payload:
                continue
            stat = path.stat()
            tmp = path.with_name(f".{path.name}.relocate.tmp")
            indent = 2 if "\n" in text.strip() else None
            tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")
            replace_file(tmp, path)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            changed += 1
        logger.info("relocated %d data files", changed)
    # Written last, so an interrupted move is finished on the next start.
    write_json(marker, current)
    return changed
