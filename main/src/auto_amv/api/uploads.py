from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile

from auto_amv.core.media_types import assert_allowed_extension, assert_media_signature
from auto_amv.core.paths import sanitize_filename
from auto_amv.pipeline.probe import MediaProbeError, probe_media

MIN_MEDIA_BYTES = 32


async def save_upload(
    upload: UploadFile,
    destination_dir: Path,
    allowed: set[str],
    kind: str,
    max_bytes: int,
    stored_name: str,
) -> Path:
    original = upload.filename or stored_name
    ext = assert_allowed_extension(original, allowed, kind)
    safe_name = sanitize_filename(f"{stored_name}{ext}")
    target = destination_dir / safe_name
    size = 0
    header = b""
    destination_dir.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            if not header:
                header = chunk[:64]
            size += len(chunk)
            if size > max_bytes:
                handle.close()
                target.unlink(missing_ok=True)
                raise ValueError(f"{kind} exceeds upload size limit")
            handle.write(chunk)
    if size == 0:
        target.unlink(missing_ok=True)
        raise ValueError(f"{kind} file is empty")
    if kind != "lyrics" and size < MIN_MEDIA_BYTES:
        target.unlink(missing_ok=True)
        raise ValueError(f"{kind} file is too small")
    try:
        assert_media_signature(header, ext, kind)
        if kind in {"video", "audio"}:
            info = probe_media(target)
            if kind == "video" and not info["has_video"]:
                raise ValueError("video file has no video stream")
            if kind == "audio" and not info["has_audio"]:
                raise ValueError("audio file has no audio stream")
            if float(info.get("duration") or 0.0) <= 0:
                raise ValueError(f"{kind} duration is invalid")
    except (ValueError, MediaProbeError) as exc:
        target.unlink(missing_ok=True)
        if isinstance(exc, MediaProbeError):
            raise ValueError(f"{kind} file could not be verified") from exc
        raise
    return target
