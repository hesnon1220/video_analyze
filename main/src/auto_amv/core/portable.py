"""Cross-platform helpers for bundled tools, fonts and file replacement."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

IS_WINDOWS = sys.platform == "win32"
BUNDLED_TOOLS = ("ffmpeg", "ffprobe")
SYSTEM_FONTS = Path("/usr/share/fonts/opentype/noto")
_CREATE_NO_WINDOW = 0x08000000


def _env_dir(name: str) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def tools_dir() -> Optional[Path]:
    return _env_dir("AUTO_AMV_TOOLS_DIR")


def bundled_fonts_dir() -> Optional[Path]:
    return _env_dir("AUTO_AMV_FONTS_DIR")


def bundled_models_dir() -> Optional[Path]:
    return _env_dir("AUTO_AMV_MODELS_ROOT")


def fonts_dir() -> Path:
    return bundled_fonts_dir() or SYSTEM_FONTS


def bundled_font(name: str = "NotoSansCJK-Regular.ttc") -> Optional[Path]:
    folder = bundled_fonts_dir()
    if folder is None:
        return None
    path = folder / name
    return path if path.is_file() else None


def limit_threads(command: list[str]) -> list[str]:
    """Bound FFmpeg's decoder, filter and encoder threads on desktop machines."""
    from auto_amv.core.machine import active_guard

    guard = active_guard()
    if guard is None or not command or command[0] != "ffmpeg" or "-i" not in command or "-threads" in command:
        return command
    count = str(guard.limits.tool_threads)
    limited = ["ffmpeg", "-filter_threads", count, "-filter_complex_threads", count]
    for arg in command[1:-1]:
        if arg == "-i":
            limited += ["-threads", count]
        limited.append(arg)
    return [*limited, "-threads", count, command[-1]]


def resolve_command(args: Sequence[str]) -> list[str]:
    """Point bundled tools at their absolute path; never fall back to the host copy."""
    command = limit_threads(list(args))
    folder = tools_dir()
    if folder is not None and command and command[0] in BUNDLED_TOOLS:
        command[0] = str(folder / (command[0] + (".exe" if IS_WINDOWS else "")))
    return command


def _options(kwargs: dict[str, Any]) -> dict[str, Any]:
    options = dict(kwargs)
    options["shell"] = False
    if "input" not in options:
        # The backend's stdin may be the lifeline to its launcher.
        options.setdefault("stdin", subprocess.DEVNULL)
    if options.get("text") or options.get("universal_newlines"):
        options.setdefault("encoding", "utf-8")
        options.setdefault("errors", "replace")
    if IS_WINDOWS:
        options["creationflags"] = options.get("creationflags", 0) | _CREATE_NO_WINDOW
    return options


def run_process(args: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
    return subprocess.run(resolve_command(args), **_options(kwargs))


def open_process(args: Sequence[str], **kwargs: Any) -> subprocess.Popen:
    return subprocess.Popen(resolve_command(args), **_options(kwargs))


def replace_file(source, target, attempts: int = 12) -> None:
    """os.replace that waits out brief locks from antivirus or readers on Windows."""
    delay = 0.02
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if not IS_WINDOWS or attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 1.6, 0.5)


def read_text(path: Path, attempts: int = 6) -> str:
    for attempt in range(attempts):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if not IS_WINDOWS or attempt == attempts - 1:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise AssertionError("unreachable")
