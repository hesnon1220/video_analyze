from __future__ import annotations

from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
LYRICS_EXTENSIONS = {".json", ".lrc", ".txt"}


def extension_of(filename: str) -> str:
    return Path(filename).suffix.lower()


def assert_allowed_extension(filename: str, allowed: set[str], kind: str) -> str:
    ext = extension_of(filename)
    if ext not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise ValueError(f"unsupported {kind} type '{ext or 'unknown'}'; allowed: {allowed_text}")
    return ext
