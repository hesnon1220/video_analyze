from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import logging

from auto_amv.core.paths import ensure_within
from auto_amv.pipeline.lyrics import detect_subtitle_font, write_ass
from auto_amv.pipeline.probe import MediaProbeError, run_command

logger = logging.getLogger(__name__)


def _concat_line(path: Path) -> str:
    posix = path.resolve().as_posix().replace("'", r"'\''")
    return f"file '{posix}'"


def render_edit(
    plan: dict[str, Any],
    audio_path: Path,
    work_dir: Path,
    output_path: Path,
    config: dict[str, Any],
    allowed_roots: list[Path],
    lyrics: Optional[list[dict[str, Any]]] = None,
) -> Path:
    render = config.get("render", {})
    width = int(render.get("width", 1280))
    height = int(render.get("height", 720))
    fps = int(render.get("fps", 30))
    crf = int(render.get("crf", 20))
    preset = str(render.get("preset", "veryfast"))
    timeout = int(render.get("timeout_sec", 1800))
    video_codec = str(render.get("video_codec", "libx264"))
    audio_codec = str(render.get("audio_codec", "aac"))

    work_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1"
    )

    for clip in plan["clips"]:
        source = Path(clip["video_path"])
        if not any(_is_within(source, root) for root in allowed_roots):
            raise ValueError("clip source is outside allowed roots")
        clip_path = work_dir / f"clip_{int(clip['index']):04d}.mp4"
        run_command(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{float(clip['source_start']):.3f}",
                "-t",
                f"{float(clip['source_duration']):.3f}",
                "-i",
                str(source),
                "-an",
                "-vf",
                vf,
                "-c:v",
                video_codec,
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                str(clip_path),
            ],
            timeout=timeout,
        )
        clip_paths.append(clip_path)

    concat_file = work_dir / "concat.txt"
    concat_file.write_text("\n".join(_concat_line(path) for path in clip_paths) + "\n", encoding="utf-8")
    silent_video = work_dir / "video_only.mp4"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(silent_video),
        ],
        timeout=timeout,
    )

    video_for_mux = silent_video
    if lyrics:
        write_ass(lyrics, work_dir / "lyrics.ass", width, height, detect_subtitle_font())
        subtitled = work_dir / "video_sub.mp4"
        try:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    "video_only.mp4",
                    "-vf",
                    "ass=lyrics.ass",
                    "-c:v",
                    video_codec,
                    "-preset",
                    preset,
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    "video_sub.mp4",
                ],
                timeout=timeout,
                cwd=str(work_dir),
            )
            video_for_mux = subtitled
        except MediaProbeError as exc:
            logger.warning("lyrics burn-in failed, continue without subtitles: %s", exc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_for_mux),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            audio_codec,
            "-shortest",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            str(output_path),
        ],
        timeout=timeout,
    )
    return output_path


def _is_within(path: Path, root: Path) -> bool:
    try:
        ensure_within(path, root)
        return True
    except Exception:
        return False
