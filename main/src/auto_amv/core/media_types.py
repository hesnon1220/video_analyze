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


def sniff_media_kind(header: bytes, ext: str) -> str:
    if ext in LYRICS_EXTENSIONS:
        return "lyrics"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio"
    if header.startswith(b"fLaC") or header.startswith(b"OggS") or header.startswith(b"ID3"):
        return "audio"
    if len(header) >= 2 and header[0] == 0xFF and header[1] in {0xFB, 0xF3, 0xF2}:
        return "audio"
    if header[4:8] == b"ftyp":
        return "audio" if ext in AUDIO_EXTENSIONS else "video"
    if header.startswith(b"\x1aE\xdf\xa3"):
        return "video"
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return "video"
    return "unknown"


def assert_media_signature(path_header: bytes, ext: str, kind: str) -> None:
    detected = sniff_media_kind(path_header, ext)
    if kind == "lyrics":
        if b"\x00" in path_header:
            raise ValueError("lyrics file contains binary data")
        return
    if detected != kind:
        raise ValueError(f"{kind} file content does not match declared type")

