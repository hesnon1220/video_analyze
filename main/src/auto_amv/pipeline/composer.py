from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import json
import logging
import shutil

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
    handle_limit = float(render.get("crossfade_handle_sec", 3.0))
    burn = bool(render.get("burn_subtitles", False))
    font_size = int(render.get("subtitle_size", 56))
    margin = int(render.get("subtitle_margin", 48))

    work_dir.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1"
    )
    clips = list(plan["clips"])
    rendered: list[dict[str, Any]] = []
    for index, clip in enumerate(clips):
        source = Path(clip["video_path"])
        if not any(_is_within(source, root) for root in allowed_roots):
            raise ValueError("clip source is outside allowed roots")
        body_frames = _clip_frame_count(clip, fps)
        head_frames, tail_frames = _handle_frames(clips, index, fps, handle_limit)
        clip_path = work_dir / f"clip_{int(clip['index']):04d}.mp4"
        _render_clip(
            clip=clip,
            source=source,
            clip_path=clip_path,
            vf=vf,
            fps=fps,
            body_frames=body_frames,
            head_frames=head_frames,
            tail_frames=tail_frames,
            video_codec=video_codec,
            preset=preset,
            crf=crf,
            timeout=timeout,
        )
        rendered.append(
            {
                "path": clip_path,
                "body_frames": body_frames,
                "head_frames": head_frames,
                "tail_frames": tail_frames,
                "transition": str(clip.get("transition") or "cut"),
            }
        )

    silent_video = work_dir / "video_only.mp4"
    total_frames = sum(item["body_frames"] for item in rendered)
    _assemble_clips(
        rendered,
        silent_video,
        work_dir,
        fps,
        video_codec,
        preset,
        crf,
        timeout,
        total_frames,
    )

    if lyrics:
        ass_path = work_dir / "lyrics.ass"
        write_ass(
            lyrics,
            ass_path,
            width,
            height,
            detect_subtitle_font(),
            font_size=font_size,
            margin=margin,
        )
        sidecar = output_path.with_suffix(".ass")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ass_path, sidecar)

    video_for_mux = silent_video
    stale_sub = work_dir / "video_sub.mp4"
    if stale_sub.exists() and not (lyrics and burn):
        stale_sub.unlink()

    if lyrics and burn:
        subtitled = work_dir / "video_sub.mp4"
        try:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    "video_only.mp4",
                    "-vf",
                    f"ass=lyrics.ass,fps={fps},setpts=N/{fps}/TB",
                    "-c:v",
                    video_codec,
                    "-preset",
                    preset,
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-bf",
                    "0",
                    "-r",
                    str(fps),
                    "-frames:v",
                    str(total_frames),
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


def rewrite_subtitles(
    work_dir: Path,
    output_path: Path,
    audio_path: Path,
    lyrics: list[dict[str, Any]],
    config: dict[str, Any],
    font_size: int,
    margin: int,
    burn: bool,
) -> Path:
    render = config.get("render", {})
    width = int(render.get("width", 1280))
    height = int(render.get("height", 720))
    fps = int(render.get("fps", 30))
    timeout = int(render.get("timeout_sec", 1800))
    silent_video = work_dir / "video_only.mp4"
    if not silent_video.exists():
        raise FileNotFoundError("找不到可重出字幕的畫面")
    ass_path = work_dir / "lyrics.ass"
    write_ass(
        lyrics,
        ass_path,
        width,
        height,
        detect_subtitle_font(),
        font_size=font_size,
        margin=margin,
    )
    sidecar = output_path.with_suffix(".ass")
    shutil.copyfile(ass_path, sidecar)
    if not burn:
        return sidecar
    total_frames = _frame_count(silent_video, fps)
    render_edit_config = dict(config)
    render_edit_config.setdefault("render", {})
    render_edit_config["render"] = {**render, "burn_subtitles": True, "subtitle_size": font_size, "subtitle_margin": margin}
    subtitled = work_dir / "video_sub.mp4"
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            "video_only.mp4",
            "-vf",
            f"ass=lyrics.ass,fps={fps},setpts=N/{fps}/TB",
            "-c:v",
            str(render.get("video_codec", "libx264")),
            "-preset",
            str(render.get("preset", "veryfast")),
            "-crf",
            str(render.get("crf", 20)),
            "-pix_fmt",
            "yuv420p",
            "-an",
            "video_sub.mp4",
        ],
        timeout=timeout,
        cwd=str(work_dir),
    )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(subtitled),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            str(render.get("audio_codec", "aac")),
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


def _render_clip(
    clip: dict[str, Any],
    source: Path,
    clip_path: Path,
    vf: str,
    fps: int,
    body_frames: int,
    head_frames: int,
    tail_frames: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
) -> None:
    body_duration = body_frames / float(fps)
    head_sec = head_frames / float(fps)
    extract_start = max(0.0, float(clip["source_start"]) - head_sec)
    frame_count = head_frames + body_frames + tail_frames
    output_duration = frame_count / float(fps)
    clip_vf = _clip_filter(vf, clip, body_duration)
    source_take = output_duration + (3.0 / float(fps))
    run_command(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{extract_start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{source_take:.3f}",
            "-map",
            "0:v:0",
            "-an",
            "-dn",
            "-vf",
            clip_vf,
            "-c:v",
            video_codec,
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-frames:v",
            str(frame_count),
            "-avoid_negative_ts",
            "make_zero",
            str(clip_path),
        ],
        timeout=timeout,
    )


def _assemble_clips(
    rendered: list[dict[str, Any]],
    silent_video: Path,
    work_dir: Path,
    fps: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    total_frames: int,
) -> None:
    if not any(item["transition"] == "dissolve" and index > 0 for index, item in enumerate(rendered)):
        trimmed = []
        for index, item in enumerate(rendered):
            if item["head_frames"] or item["tail_frames"]:
                trimmed_path = work_dir / f"body_{index:04d}.mp4"
                _trim_frames(item["path"], trimmed_path, item["head_frames"], item["body_frames"], fps, video_codec, preset, crf, timeout)
                trimmed.append(trimmed_path)
            else:
                trimmed.append(item["path"])
        _concat_clips(trimmed, silent_video, work_dir, fps, video_codec, preset, crf, timeout, total_frames)
        return

    current = _clip_piece(
        rendered[0],
        work_dir / "piece_0000.mp4",
        start_frame=rendered[0]["head_frames"],
        frame_count=rendered[0]["body_frames"] + rendered[0]["tail_frames"],
        fps=fps,
        video_codec=video_codec,
        preset=preset,
        crf=crf,
        timeout=timeout,
    )
    current_frames = rendered[0]["body_frames"] + rendered[0]["tail_frames"]
    held_tail = rendered[0]["tail_frames"]
    for index, item in enumerate(rendered[1:], start=1):
        next_path = work_dir / f"xfade_{index:04d}.mp4"
        wants_dissolve = item["transition"] == "dissolve" and item["head_frames"] > 0 and held_tail > 0
        if wants_dissolve:
            overlap = held_tail + item["head_frames"]
            right = _clip_piece(
                item,
                work_dir / f"piece_{index:04d}.mp4",
                start_frame=0,
                frame_count=item["head_frames"] + item["body_frames"] + item["tail_frames"],
                fps=fps,
                video_codec=video_codec,
                preset=preset,
                crf=crf,
                timeout=timeout,
            )
            expected_frames = current_frames + item["head_frames"] + item["body_frames"] + item["tail_frames"] - overlap
            _xfade_pair(
                current,
                right,
                next_path,
                current_frames,
                overlap,
                fps,
                video_codec,
                preset,
                crf,
                timeout,
                expected_frames,
            )
            current_frames = expected_frames
            held_tail = item["tail_frames"]
        else:
            if held_tail:
                trimmed = work_dir / f"held_{index:04d}.mp4"
                body_frames = current_frames - held_tail
                _trim_frames(current, trimmed, 0, body_frames, fps, video_codec, preset, crf, timeout)
                current = trimmed
                current_frames = body_frames
            right = _clip_piece(
                item,
                work_dir / f"piece_{index:04d}.mp4",
                start_frame=item["head_frames"],
                frame_count=item["body_frames"] + item["tail_frames"],
                fps=fps,
                video_codec=video_codec,
                preset=preset,
                crf=crf,
                timeout=timeout,
            )
            right_frames = item["body_frames"] + item["tail_frames"]
            expected_frames = current_frames + right_frames
            _concat_clips(
                [current, right],
                next_path,
                work_dir,
                fps,
                video_codec,
                preset,
                crf,
                timeout,
                expected_frames,
            )
            current_frames = expected_frames
            held_tail = item["tail_frames"]
        current = next_path
        actual_frames = _video_frames(current, fps)
        if actual_frames != current_frames:
            raise MediaProbeError(
                f"assembled clip {index} has {actual_frames} frames, expected {current_frames}"
            )
    if held_tail:
        trimmed = work_dir / "held_end.mp4"
        _trim_frames(current, trimmed, 0, current_frames - held_tail, fps, video_codec, preset, crf, timeout)
        current = trimmed
        current_frames -= held_tail
    if current_frames != total_frames or _video_frames(current, fps) != total_frames:
        raise MediaProbeError(
            f"assembled video has {_video_frames(current, fps)} frames, expected {total_frames}"
        )
    shutil.copyfile(current, silent_video)


def _concat_clips(
    clip_paths: list[Path],
    output_path: Path,
    work_dir: Path,
    fps: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    total_frames: int,
) -> None:
    concat_file = work_dir / "concat.txt"
    concat_file.write_text("\n".join(_concat_line(path) for path in clip_paths) + "\n", encoding="utf-8")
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
            "-map",
            "0:v:0",
            "-vf",
            f"setpts=N/{fps}/TB,fps={fps}",
            "-an",
            "-dn",
            "-c:v",
            video_codec,
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-r",
            str(fps),
            "-frames:v",
            str(total_frames),
            str(output_path),
        ],
        timeout=timeout,
    )


def _clip_piece(
    item: dict[str, Any],
    dest: Path,
    start_frame: int,
    frame_count: int,
    fps: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
) -> Path:
    source_frames = item["head_frames"] + item["body_frames"] + item["tail_frames"]
    if start_frame == 0 and frame_count == source_frames:
        return item["path"]
    _trim_frames(item["path"], dest, start_frame, frame_count, fps, video_codec, preset, crf, timeout)
    return dest


def _trim_frames(
    source: Path,
    dest: Path,
    start_frame: int,
    frame_count: int,
    fps: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
) -> None:
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count},setpts=N/{fps}/TB,fps={fps}",
            "-an",
            "-c:v",
            video_codec,
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-frames:v",
            str(frame_count),
            str(dest),
        ],
        timeout=timeout,
    )


def _xfade_pair(
    left: Path,
    right: Path,
    dest: Path,
    left_frames: int,
    overlap: int,
    fps: int,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    expected_frames: int,
) -> None:
    duration = overlap / float(fps)
    offset = max(left_frames - overlap, 0) / float(fps)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            f"[0:v][1:v]xfade=transition=fade:duration={duration:.6f}:offset={offset:.6f}[v]",
            "-map",
            "[v]",
            "-an",
            "-c:v",
            video_codec,
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-frames:v",
            str(expected_frames),
            str(dest),
        ],
        timeout=timeout,
    )


def _available_handle_frames(clip: dict[str, Any], fps: int, side: str, handle_limit: float) -> int:
    body = max(float(clip.get("source_duration") or 0.0), 0.2)
    window_start = float(clip.get("window_start") or 0.0)
    window_end = float(clip.get("window_end") or (float(clip["source_start"]) + body + handle_limit))
    source_start = float(clip["source_start"])
    source_end = source_start + body
    if side == "head":
        available = max(0.0, source_start - window_start)
    else:
        available = max(0.0, window_end - source_end)
    return max(0, int(available * fps + 1e-6))


def _dissolve_handles(
    clips: list[dict[str, Any]],
    index: int,
    fps: int,
    handle_limit: float,
) -> tuple[int, int]:
    if index <= 0 or str(clips[index].get("transition") or "") != "dissolve":
        return 0, 0
    previous = clips[index - 1]
    current = clips[index]
    previous_body = _clip_frame_count(previous, fps)
    current_body = _clip_frame_count(current, fps)
    limit = max(1, int(round(handle_limit * fps)))
    tail_cap = min(limit, _available_handle_frames(previous, fps, "tail", handle_limit), max(0, previous_body - 1))
    head_cap = min(limit, _available_handle_frames(current, fps, "head", handle_limit), max(0, current_body - 1))
    overlap = min(limit, previous_body, current_body, tail_cap + head_cap)
    if overlap < 2 or tail_cap <= 0 or head_cap <= 0:
        return 0, 0
    tail = min(tail_cap, overlap // 2)
    head = min(head_cap, overlap - tail)
    if tail + head < overlap:
        tail = min(tail_cap, overlap - head)
    if tail <= 0 or head <= 0:
        return 0, 0
    return tail, head


def _handle_frames(
    clips: list[dict[str, Any]],
    index: int,
    fps: int,
    handle_limit: float,
) -> tuple[int, int]:
    head = 0
    tail = 0
    if index > 0:
        _, head = _dissolve_handles(clips, index, fps, handle_limit)
    if index + 1 < len(clips):
        tail, _ = _dissolve_handles(clips, index + 1, fps, handle_limit)
    return head, tail


def _video_frames(path: Path, fps: int) -> int:
    from auto_amv.pipeline.probe import probe_media

    completed = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "json",
            str(path),
        ],
        timeout=30,
    )
    payload = json.loads(completed.stdout or "{}")
    streams = payload.get("streams") or []
    if streams and str(streams[0].get("nb_frames") or "").isdigit():
        return int(streams[0]["nb_frames"])
    info = probe_media(path)
    return max(1, int(round(float(info.get("duration") or 0.0) * fps)))


def _clip_frame_count(clip: dict[str, Any], fps: int) -> int:
    if clip.get("timeline_start") is not None and clip.get("timeline_end") is not None:
        start_frame = int(round(float(clip["timeline_start"]) * fps))
        end_frame = int(round(float(clip["timeline_end"]) * fps))
        return max(1, end_frame - start_frame)
    duration = max(0.2, float(clip.get("source_duration") or 0.0))
    return max(1, int(round(duration * fps)))


def _clip_filter(base_vf: str, clip: dict[str, Any], duration: float) -> str:
    transition = str(clip.get("transition") or "cut").strip().lower()
    if transition == "fade" and duration > 0.6:
        fade = min(0.25, duration / 4)
        return (
            f"{base_vf},fade=t=in:st=0:d={fade:.3f},"
            f"fade=t=out:st={max(duration - fade, 0.0):.3f}:d={fade:.3f}"
        )
    if transition == "flash" and duration > 0.4:
        return f"{base_vf},fade=t=in:st=0:d=0.12:color=white"
    return base_vf


def _frame_count(path: Path, fps: int) -> int:
    from auto_amv.pipeline.probe import probe_media

    info = probe_media(path)
    duration = float(info.get("duration") or 0.0)
    return max(1, int(round(duration * fps)))


def _is_within(path: Path, root: Path) -> bool:
    try:
        ensure_within(path, root)
        return True
    except Exception:
        return False
