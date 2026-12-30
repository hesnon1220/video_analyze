"""Expose bundled fonts to FFmpeg filters through plain relative paths."""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from auto_amv.core.portable import bundled_fonts_dir

_PLAIN = re.compile(r"^[A-Za-z0-9_./-]+$")


def _needed(folder: Path, ass_path: Path) -> list[Path]:
    try:
        script = ass_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        script = "Serif"
    families = ["NotoSans"] + (["NotoSerif"] if "Serif" in script else [])
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.name.startswith(tuple(families))]


@contextmanager
def ass_filter(work_dir: Path, name: str = "lyrics.ass") -> Iterator[str]:
    """Yield an ass filter for FFmpeg running inside work_dir."""
    folder = bundled_fonts_dir()
    if folder is None or not folder.is_dir():
        yield f"ass={name}"
        return
    try:
        relative = Path(os.path.relpath(folder.resolve(), Path(work_dir).resolve())).as_posix()
    except ValueError:  # another drive on Windows
        relative = ""
    if relative and _PLAIN.match(relative):
        yield f"ass={name}:fontsdir={relative}"
        return
    staging = Path(tempfile.mkdtemp(prefix="fonts_", dir=work_dir))
    try:
        for font in _needed(folder, Path(work_dir) / name):
            try:
                os.link(font, staging / font.name)
            except OSError:
                shutil.copyfile(font, staging / font.name)
        yield f"ass={name}:fontsdir={staging.name}"
    finally:
        shutil.rmtree(staging, ignore_errors=True)
