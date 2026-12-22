from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile

from auto_amv.core.media_types import assert_allowed_extension
from auto_amv.core.paths import sanitize_filename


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
    destination_dir.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                handle.close()
                target.unlink(missing_ok=True)
                raise ValueError(f"{kind} exceeds upload size limit")
            handle.write(chunk)
    if size == 0:
        target.unlink(missing_ok=True)
        raise ValueError(f"{kind} file is empty")
    return target
