from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Optional

from auto_amv.core.paths import PathSandboxError, ensure_within, job_dir

ARCHIVE_NAMES = (
    "conan_hanzawa",
    "refine_smoke",
    "sample_style_review",
    "smoke",
    "ui_verify",
)
TIMELINE_CHARTS = (
    "color_curve.png",
    "spectrogram.png",
    "color_spectrum_compare.png",
)
FILM_EXTS = ("mp4", "mov", "mkv", "webm")
FILM_MIME = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}


def export_dir(exports_root: Path, job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise PathSandboxError("invalid job id")
    return ensure_within(exports_root / job_id, exports_root)


def film_candidates(job_directory: Path, export_directory: Path) -> list[Path]:
    found: list[Path] = []
    for folder, stem in ((export_directory, "film"), (job_directory, "result")):
        matches = [folder / f"{stem}.{ext}" for ext in FILM_EXTS if (folder / f"{stem}.{ext}").exists()]
        matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        found.extend(matches)
    return found


def film_path(job_directory: Path, export_directory: Path) -> Path:
    candidates = film_candidates(job_directory, export_directory)
    if candidates:
        return candidates[0]
    return export_directory / "film.mp4"


def film_mime(path: Path) -> str:
    return FILM_MIME.get(path.suffix.lower(), "video/mp4")


def subtitle_path(job_directory: Path, export_directory: Path) -> Path:
    for candidate in (export_directory / "lyrics.ass", export_directory / "film.ass", job_directory / "result.ass"):
        if candidate.exists():
            return candidate
    return export_directory / "lyrics.ass"


def chart_path(job_directory: Path, export_directory: Path, chart_name: str) -> Path:
    exported = export_directory / "timeline" / chart_name
    if exported.exists():
        return exported
    return job_directory / "work" / "timeline_qa" / chart_name


def _exported_film_name(export_directory: Path, source: Path) -> str:
    suffix = source.suffix.lower().lstrip(".") or "mp4"
    if suffix not in FILM_EXTS:
        suffix = "mp4"
    return f"film.{suffix}"


def publish_job_export(
    job_directory: Path,
    export_directory: Path,
    result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    export_directory.mkdir(parents=True, exist_ok=True)
    film = film_path(job_directory, export_directory)
    if not film.exists():
        raise FileNotFoundError("找不到成片")
    target_name = _exported_film_name(export_directory, film)
    target_film = export_directory / target_name
    if film.resolve() != target_film.resolve():
        shutil.copy2(film, target_film)
        if film.parent == job_directory and film.name.startswith("result."):
            film.unlink()
    for leftover in export_directory.glob("film.*"):
        if leftover.name != target_name and leftover.suffix.lower().lstrip(".") in FILM_EXTS:
            leftover.unlink()
    sidecar = None
    for candidate in (
        export_directory / "film.ass",
        job_directory / "result.ass",
        export_directory / "lyrics.ass",
    ):
        if candidate.exists():
            sidecar = candidate
            break
    if sidecar is not None:
        target_ass = export_directory / "lyrics.ass"
        if sidecar.resolve() != target_ass.resolve():
            shutil.copy2(sidecar, target_ass)
        if sidecar.name == "film.ass" and sidecar.parent == export_directory:
            sidecar.unlink()
        legacy_ass = job_directory / "result.ass"
        if legacy_ass.exists():
            legacy_ass.unlink()
    timeline_src = job_directory / "work" / "timeline_qa"
    if timeline_src.exists():
        timeline_dst = export_directory / "timeline"
        timeline_dst.mkdir(parents=True, exist_ok=True)
        for name in TIMELINE_CHARTS:
            source = timeline_src / name
            if source.exists():
                shutil.copy2(source, timeline_dst / name)
    payload = {
        "job_id": job_directory.name,
        "film": target_name,
        "lyrics": "lyrics.ass" if (export_directory / "lyrics.ass").exists() else None,
        "timeline": "timeline" if (export_directory / "timeline").exists() else None,
        "bpm": (result or {}).get("bpm"),
        "style": (result or {}).get("style"),
        "clip_count": (result or {}).get("clip_count"),
        "duration": (result or {}).get("duration"),
    }
    (export_directory / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def organize_output(output_dir: Path, jobs_root: Path, exports_root: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs_root.mkdir(parents=True, exist_ok=True)
    exports_root.mkdir(parents=True, exist_ok=True)
    archive_root = output_dir / "archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVE_NAMES:
        source = output_dir / name
        target = archive_root / name
        if source.exists() and source.is_dir() and not target.exists():
            try:
                source.rename(target)
            except OSError:
                continue
    if not jobs_root.exists():
        return
    for directory in jobs_root.iterdir():
        if not directory.is_dir():
            continue
        try:
            job_dir(jobs_root, directory.name)
        except PathSandboxError:
            continue
        record_path = directory / "job.json"
        if not record_path.exists():
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("status") != "succeeded":
            continue
        export_directory = export_dir(exports_root, directory.name)
        if any((export_directory / f"film.{ext}").exists() for ext in FILM_EXTS):
            continue
        if not any((directory / f"result.{ext}").exists() for ext in FILM_EXTS):
            continue
        publish_job_export(directory, export_directory, record.get("result") or {})
