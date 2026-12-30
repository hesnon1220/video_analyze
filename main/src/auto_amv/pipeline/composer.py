from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import json
import logging
import os
import shutil
from contextvars import ContextVar
from functools import wraps

from auto_amv.core.portable import bundled_font, replace_file
from auto_amv.pipeline.fonts import ass_filter
from auto_amv.core.paths import ensure_within
from auto_amv.pipeline.lyrics import detect_subtitle_font, write_ass
from auto_amv.pipeline import render_progress
from auto_amv.pipeline.probe import MediaProbeError, run_command
from auto_amv.pipeline.render_profile import audio_encode_args, normalize_render, video_encode_args

logger = logging.getLogger(__name__)
_OUTPUT_ENCODING: ContextVar[dict[str, Any]] = ContextVar("output_encoding", default={})


def _with_output_encoding(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        import inspect

        bound = inspect.signature(function).bind(*args, **kwargs)
        config = bound.arguments.get("config") or {}
        token = _OUTPUT_ENCODING.set(dict(config.get("render") or {}))
        try:
            return function(*args, **kwargs)
        finally:
            _OUTPUT_ENCODING.reset(token)

    return wrapped


def _concat_line(path: Path) -> str:
    posix = path.resolve().as_posix().replace("'", r"'\''")
    return f"file '{posix}'"


@_with_output_encoding
def render_edit(
    plan: dict[str, Any],
    audio_path: Path,
    work_dir: Path,
    output_path: Path,
    config: dict[str, Any],
    allowed_roots: list[Path],
    lyrics: Optional[list[dict[str, Any]]] = None,
) -> Path:
    render = {**(config.get("render") or {}), **normalize_render(config.get("render") or {})}
    width = int(render["width"])
    height = int(render["height"])
    fps = _resolve_fps(plan, render)
    crf = int(render["crf"])
    preset = str(render["preset"])
    intermediate_crf = int(render.get("intermediate_crf", crf if preset == "ultrafast" else 12))
    intermediate_preset = str(render.get("intermediate_preset", preset if preset == "ultrafast" else "veryfast"))
    timeout = int(render.get("timeout_sec", 1800))
    video_codec = str(render["video_codec"])
    audio_codec = str(render["audio_codec"])
    handle_limit = float(render.get("crossfade_handle_sec", 3.0))
    dissolve_sec = float(render.get("crossfade_sec", 0.5))
    end_card_sec = float(render.get("end_card_sec", 0.0))
    end_card_text = str(render.get("end_card_text") or "自動剪歌姬")
    from auto_amv.pipeline.subtitles import output_mode, render_subtitles

    subtitle_mode = output_mode(render)
    burn = subtitle_mode == "burn"
    embed = subtitle_mode == "embed" and bool(lyrics)
    if embed and output_path.suffix.lower() != ".mkv":
        raise MediaProbeError("只有 MKV 可以封裝字幕軌")

    work_dir.mkdir(parents=True, exist_ok=True)
    fit_mode = str(render.get("fit_mode") or "pad")
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={_fps_text(fps)},setsar=1"
    )
    if fit_mode == "crop":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},fps={_fps_text(fps)},setsar=1"
        )
    if fit_mode == "blur":
        vf = (
            f"split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},boxblur=20:2[blurred];"
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease[front];"
            f"[blurred][front]overlay=(W-w)/2:(H-h)/2,fps={_fps_text(fps)},setsar=1"
        )
    clips = list(plan["clips"])
    dissolves = any(clip.get("transition") == "dissolve" for clip in clips[1:])
    # Rough share of the time each pass takes.
    render_progress.plan(work_dir, {
        "clips": 12, "transitions": 10 if dissolves else 0, "concat": 10,
        "card": 10 if end_card_sec > 0 else 0, "deliver": 28,
        "subtitles": 28 if lyrics and burn else 0, "mux": 2,
    })
    render_progress.begin("clips", "剪切片段")
    rendered: list[dict[str, Any]] = []
    for index, clip in enumerate(clips):
        render_progress.step(index, len(clips))
        source = Path(clip["video_path"])
        if not any(_is_within(source, root) for root in allowed_roots):
            raise ValueError("clip source is outside allowed roots")
        body_frames = _clip_frame_count(clip, fps)
        head_frames, tail_frames = _handle_frames(clips, index, fps, handle_limit, dissolve_sec)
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
            preset=intermediate_preset,
            crf=intermediate_crf,
            timeout=timeout,
        )
        _ensure_frames(
            clip_path,
            head_frames + body_frames + tail_frames,
            fps,
            video_codec,
            intermediate_preset,
            intermediate_crf,
            timeout,
            f"clip {index}",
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
        intermediate_preset,
        intermediate_crf,
        timeout,
        total_frames,
    )
    if end_card_sec > 0:
        render_progress.begin("card", "加入片尾")
        silent_video = _append_end_card(
            silent_video,
            work_dir,
            width,
            height,
            fps,
            end_card_sec,
            end_card_text,
            video_codec,
            intermediate_preset,
            intermediate_crf,
            timeout,
        )
        total_frames = _video_frames(silent_video, fps)
    render_progress.begin("deliver", "編碼成片")
    silent_video = _deliver_video(
        silent_video,
        work_dir / "video_deliver.mp4",
        fps,
        video_codec,
        preset,
        crf,
        timeout,
        total_frames,
    )
    if silent_video.name != "video_only.mp4":
        delivered = work_dir / "video_only.mp4"
        shutil.copyfile(silent_video, delivered)
        silent_video = delivered

    if lyrics:
        ass_path = work_dir / "lyrics.ass"
        render_subtitles(lyrics, ass_path, width, height, config)
        sidecar = output_path.with_suffix(".ass")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ass_path, sidecar)

    else:
        (work_dir / "lyrics.ass").unlink(missing_ok=True)
        output_path.with_suffix(".ass").unlink(missing_ok=True)

    video_for_mux = silent_video
    stale_sub = work_dir / "video_sub.mp4"
    if stale_sub.exists() and not (lyrics and burn):
        stale_sub.unlink()

    if lyrics and burn:
        subtitled = work_dir / "video_sub.mp4"
        render_progress.begin("subtitles", "壓上字幕")
        try:
            with ass_filter(work_dir) as subtitles:
                render_progress.encode(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        "video_only.mp4",
                        "-vf",
                        f"{subtitles},fps={_fps_text(fps)},setpts=N/{_fps_pts(fps)}/TB",
                        *_encode_flags(video_codec, preset, crf),
                        "-r",
                        _fps_text(fps),
                        "-frames:v",
                        str(total_frames),
                        "-an",
                        "video_sub.mp4",
                    ],
                    timeout=timeout,
                    frames=total_frames,
                    cwd=str(work_dir),
                    run=run_command,
                )
            video_for_mux = subtitled
        except MediaProbeError as exc:
            if isinstance(config.get("subtitles"), dict):
                raise
            logger.warning("lyrics burn-in failed, continue without subtitles: %s", exc, extra={"report": True})

    render_progress.begin("mux", "合併音樂")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_duration = total_frames / float(fps)
    mux_audio = _pad_audio_if_needed(audio_path, work_dir, output_duration, end_card_sec, timeout)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_for_mux),
            "-i",
            str(mux_audio),
            "-c:v",
            "copy",
            *_audio_flags(audio_codec),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            f"{output_duration:.3f}",
            *(["-movflags", "+faststart"] if output_path.suffix.lower() in {".mp4", ".mov"} else []),
            str(output_path),
        ],
        timeout=timeout,
    )
    if embed:
        _embed_subtitles(output_path, work_dir / "lyrics.ass", config, timeout)
    return output_path


def _embed_subtitles(output_path: Path, ass_path: Path, config: dict[str, Any], timeout: int) -> None:
    language = str((config.get("subtitles") or {}).get("language") or "auto")
    code = {"ja": "jpn", "zh": "zho", "en": "eng", "ko": "kor"}.get(language, "und")
    temporary = output_path.with_name(output_path.stem + ".embedding.mkv")
    try:
        run_command(
            [
                "ffmpeg", "-y",
                "-i", str(output_path),
                "-i", str(ass_path),
                "-map", "0:v:0",
                "-map", "0:a:0",
                "-map", "1:s:0",
                "-c:v", "copy",
                "-c:a", "copy",
                "-c:s", "ass",
                "-metadata:s:s:0", f"language={code}",
                "-metadata:s:s:0", "title=歌詞",
                "-disposition:s:0", "default",
                str(temporary),
            ],
            timeout=timeout,
        )
        replace_file(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


_RENDER_KEEP = {"video_only.mp4", "video_only.mkv", "lyrics.ass"}
_RENDER_PREFIXES = ("clip_", "xfade_", "piece_", "held_", "body_")
_RENDER_NAMES = {
    "video_with_card.mp4",
    "video_with_card.mkv",
    "video_deliver.mp4",
    "video_deliver.mkv",
    "video_sub.mp4",
    "video_sub.mkv",
    "end_card.mp4",
    "end_card.mkv",
    "concat.txt",
    "audio_padded.wav",
    render_progress.PROGRESS_FILE,
}


def cleanup_render_intermediates(work_dir: Path) -> int:
    if not work_dir.exists():
        return 0
    removed = 0
    for path in work_dir.iterdir():
        if not path.is_file() or path.name in _RENDER_KEEP:
            continue
        if path.name in _RENDER_NAMES or path.name.startswith(_RENDER_PREFIXES):
            path.unlink()
            removed += 1
    return removed


@_with_output_encoding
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
    render = {**(config.get("render") or {}), **normalize_render(config.get("render") or {})}
    width = int(render["width"])
    height = int(render["height"])
    timeout = int(render.get("timeout_sec", 1800))
    video_codec = str(render["video_codec"])
    audio_codec = str(render["audio_codec"])
    preset = str(render["preset"])
    crf = int(render["crf"])
    silent_video = work_dir / "video_only.mp4"
    if not silent_video.exists():
        raise FileNotFoundError("找不到可重出字幕的畫面")
    ass_path = work_dir / "lyrics.ass"
    from auto_amv.pipeline.subtitles import effective_settings, write_styled_ass

    styled = effective_settings(config)
    if styled is not None:
        write_styled_ass(lyrics, ass_path, width, height, styled)
    else:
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
    embed = render.get("subtitle_output") == "embed" and bool(lyrics)
    if embed and output_path.suffix.lower() != ".mkv":
        raise MediaProbeError("只有 MKV 可以封裝字幕軌")
    if not burn and not embed:
        return sidecar
    from auto_amv.pipeline.probe import probe_media

    fps = float(probe_media(silent_video).get("fps") or 0.0) or _resolve_fps({"clips": []}, render)
    total_frames = _video_frames(silent_video, fps)
    subtitled = work_dir / "video_sub.mp4"
    if embed:
        subtitled = silent_video
    else:
        with ass_filter(work_dir) as subtitles:
            run_command(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    "video_only.mp4",
                    "-vf",
                    f"{subtitles},fps={_fps_text(fps)},setpts=N/{_fps_pts(fps)}/TB",
                    *_encode_flags(video_codec, preset, crf),
                    "-frames:v",
                    str(total_frames),
                    "-an",
                    "video_sub.mp4",
                ],
                timeout=timeout,
                cwd=str(work_dir),
            )
    output_duration = total_frames / float(fps)
    mux_audio = _pad_audio_if_needed(audio_path, work_dir, output_duration, 0.0, timeout)
    temporary = output_path.with_name(output_path.stem + ".rewriting" + output_path.suffix)
    try:
        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(subtitled),
                "-i",
                str(mux_audio),
                "-c:v",
                "copy",
                *_audio_flags(audio_codec),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-t",
                f"{output_duration:.3f}",
                *(["-movflags", "+faststart"] if output_path.suffix.lower() in {".mp4", ".mov"} else []),
                str(temporary),
            ],
            timeout=timeout,
        )
        if embed:
            _embed_subtitles(temporary, ass_path, config, timeout)
        replace_file(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def _render_clip(
    clip: dict[str, Any],
    source: Path,
    clip_path: Path,
    vf: str,
    fps: float,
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
    tail_sec = tail_frames / float(fps)
    extract_start = max(0.0, float(clip["source_start"]) - head_sec)
    frame_count = head_frames + body_frames + tail_frames
    clip_vf = _clip_filter(vf, clip, body_duration)
    use_complex = "split=2" in vf
    playback_rate = float(clip.get("playback_rate") or 1.0)
    source_body = float(clip.get("source_duration") or body_duration)
    if abs(playback_rate - 1.0) > 0.001:
        clip_vf = f"{clip_vf},setpts=PTS/{playback_rate:.4f},fps={_fps_text(fps)}"
    source_take = head_sec + source_body + tail_sec + (3.0 / float(fps))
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
            "-an",
            "-dn",
            *(["-filter_complex", f"[0:v:0]{clip_vf}[out]", "-map", "[out]"] if use_complex else ["-map", "0:v:0", "-vf", clip_vf]),
            *_encode_flags(video_codec, preset, crf, intra=True),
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
    fps: float,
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
        render_progress.begin("concat", "合併片段")
        _concat_clips(trimmed, silent_video, work_dir, fps, video_codec, preset, crf, timeout, total_frames)
        _ensure_frames(silent_video, total_frames, fps, video_codec, preset, crf, timeout, "assembled video")
        return

    # Build small body and transition pieces, then join them once.
    # Re-encoding the accumulated video for every clip grows quadratically.
    pieces: list[Path] = []

    def overlap_at(index: int) -> int:
        if index <= 0 or index >= len(rendered):
            return 0
        item = rendered[index]
        previous = rendered[index - 1]
        if item["transition"] == "dissolve" and item["head_frames"] > 0 and previous["tail_frames"] > 0:
            return int(previous["tail_frames"] + item["head_frames"])
        return 0

    render_progress.begin("transitions", "製作轉場")
    for index, item in enumerate(rendered):
        render_progress.step(index, len(rendered))
        length = int(item["head_frames"] + item["body_frames"] + item["tail_frames"])
        incoming = overlap_at(index)
        outgoing = overlap_at(index + 1)
        if incoming:
            previous = rendered[index - 1]
            previous_length = int(previous["head_frames"] + previous["body_frames"] + previous["tail_frames"])
            left = work_dir / f"piece_{index:04d}_left.mp4"
            right = work_dir / f"piece_{index:04d}_right.mp4"
            _trim_frames(previous["path"], left, previous_length - incoming, incoming, fps, video_codec, preset, crf, timeout)
            _trim_frames(item["path"], right, 0, incoming, fps, video_codec, preset, crf, timeout)
            _ensure_frames(left, incoming, fps, video_codec, preset, crf, timeout, f"transition {index}")
            _ensure_frames(right, incoming, fps, video_codec, preset, crf, timeout, f"transition {index}")
            transition = work_dir / f"xfade_{index:04d}.mp4"
            _xfade_pair(left, right, transition, incoming, incoming, fps, video_codec, preset, crf, timeout, incoming)
            _ensure_frames(transition, incoming, fps, video_codec, preset, crf, timeout, f"assembled clip {index}")
            pieces.append(transition)

        start = incoming if incoming else int(item["head_frames"])
        end = length - outgoing if outgoing else int(item["head_frames"] + item["body_frames"])
        count = end - start
        if count < 0:
            raise MediaProbeError(f"assembled clip {index} has overlapping transitions")
        if count == 0:
            continue
        piece = _clip_piece(
            item,
            work_dir / f"piece_{index:04d}.mp4",
            start_frame=start,
            frame_count=count,
            fps=fps,
            video_codec=video_codec,
            preset=preset,
            crf=crf,
            timeout=timeout,
        )
        if piece == item["path"] and _video_frames(piece, fps) != count:
            copied = work_dir / f"piece_{index:04d}.mp4"
            shutil.copyfile(piece, copied)
            piece = copied
        _ensure_frames(piece, count, fps, video_codec, preset, crf, timeout, f"assembled clip {index}")
        pieces.append(piece)

    render_progress.begin("concat", "合併片段")
    _concat_clips(pieces, silent_video, work_dir, fps, video_codec, preset, crf, timeout, total_frames)
    _ensure_frames(silent_video, total_frames, fps, video_codec, preset, crf, timeout, "assembled video")


def _ensure_frames(
    path: Path,
    expected: int,
    fps: float,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    label: str,
) -> None:
    actual = _video_frames(path, fps)
    if actual == expected:
        return
    tolerance = max(3, int(round(fps)))
    if actual <= 0 or abs(actual - expected) > tolerance:
        raise MediaProbeError(f"{label} has {actual} frames, expected {expected}")
    logger.warning("%s has %s frames, correcting to %s", label, actual, expected)
    repaired = path.with_name(f"held_repair_{path.name}")
    missing = max(0, expected - actual)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            f"tpad=stop_mode=clone:stop={missing},settb=AVTB,"
            f"setpts=N/{_fps_pts(fps)}/TB,trim=end_frame={expected}",
            "-an",
            *_encode_flags(video_codec, preset, crf, intra=True),
            "-frames:v",
            str(expected),
            str(repaired),
        ],
        timeout=timeout,
    )
    fixed = _video_frames(repaired, fps)
    if fixed != expected:
        repaired.unlink(missing_ok=True)
        raise MediaProbeError(f"{label} has {fixed} frames, expected {expected}")
    replace_file(repaired, path)


def _concat_clips(
    clip_paths: list[Path],
    output_path: Path,
    work_dir: Path,
    fps: float,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    total_frames: int,
) -> None:
    concat_file = work_dir / "concat.txt"
    concat_file.write_text("\n".join(_concat_line(path) for path in clip_paths) + "\n", encoding="utf-8")
    render_progress.encode(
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
            f"setpts=N/{_fps_pts(fps)}/TB,fps={_fps_text(fps)}",
            "-an",
            "-dn",
            *_encode_flags(video_codec, preset, crf, intra=True),
            "-r",
            _fps_text(fps),
            "-frames:v",
            str(total_frames),
            str(output_path),
        ],
        timeout=timeout,
        frames=total_frames,
        run=run_command,
    )


def _clip_piece(
    item: dict[str, Any],
    dest: Path,
    start_frame: int,
    frame_count: int,
    fps: float,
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
    fps: float,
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
            f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count},setpts=N/{_fps_pts(fps)}/TB,fps={_fps_text(fps)}",
            "-an",
            *_encode_flags(video_codec, preset, crf, intra=True),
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
    fps: float,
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
            f"[0:v][1:v]xfade=transition=fade:duration={duration:.6f}:offset={offset:.6f},setpts=N/{_fps_pts(fps)}/TB[v]",
            "-map",
            "[v]",
            "-an",
            *_encode_flags(video_codec, preset, crf, intra=True),
            "-r",
            _fps_text(fps),
            "-frames:v",
            str(expected_frames),
            str(dest),
        ],
        timeout=timeout,
    )


def _available_handle_frames(clip: dict[str, Any], fps: float, side: str, handle_limit: float) -> int:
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
    fps: float,
    handle_limit: float,
    dissolve_sec: float,
) -> tuple[int, int]:
    if index <= 0 or str(clips[index].get("transition") or "") != "dissolve":
        return 0, 0
    previous = clips[index - 1]
    current = clips[index]
    previous_body = _clip_frame_count(previous, fps)
    current_body = _clip_frame_count(current, fps)
    # Handles may reach back up to handle_limit, but the on-screen dissolve stays short.
    fade_frames = max(2, int(round(max(dissolve_sec, 0.2) * fps)))
    if previous_body < fade_frames * 2 or current_body < fade_frames * 2:
        return 0, 0
    limit = max(1, int(round(handle_limit * fps)))
    tail_cap = min(limit, _available_handle_frames(previous, fps, "tail", handle_limit), max(0, previous_body - 1))
    head_cap = min(limit, _available_handle_frames(current, fps, "head", handle_limit), max(0, current_body - 1))
    overlap = min(fade_frames, previous_body // 3, current_body // 3, tail_cap + head_cap)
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
    fps: float,
    handle_limit: float,
    dissolve_sec: float,
) -> tuple[int, int]:
    head = 0
    tail = 0
    if index > 0:
        _, head = _dissolve_handles(clips, index, fps, handle_limit, dissolve_sec)
    if index + 1 < len(clips):
        tail, _ = _dissolve_handles(clips, index + 1, fps, handle_limit, dissolve_sec)
    return head, tail


def _video_frames(path: Path, fps: float) -> int:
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


def _clip_frame_count(clip: dict[str, Any], fps: float) -> int:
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


def _encode_flags(video_codec: str, preset: str, crf: int, intra: bool = False) -> list[str]:
    args = video_encode_args(video_codec, preset, crf)
    bitrate = int(_OUTPUT_ENCODING.get().get("video_bitrate") or 0)
    if bitrate > 0 and not intra:
        cleaned: list[str] = []
        index = 0
        while index < len(args):
            if args[index] in {"-crf", "-b:v"}:
                index += 2
                continue
            cleaned.append(args[index])
            index += 1
        args = cleaned + ["-b:v", f"{bitrate}k", "-maxrate", f"{bitrate}k", "-bufsize", f"{bitrate * 2}k"]
    if intra and video_codec in {"libx264", "libx265"}:
        args.extend(_intra_args(crf))
    return args


def _audio_flags(audio_codec: str) -> list[str]:
    args = audio_encode_args(audio_codec)
    bitrate = int(_OUTPUT_ENCODING.get().get("audio_bitrate") or 0)
    if bitrate > 0:
        args[args.index("-b:a") + 1] = f"{bitrate}k"
    return args


def _intra_args(crf: int) -> list[str]:
    if crf <= 14:
        return ["-g", "1"]
    return []


def _fps_text(fps: float) -> str:
    if abs(fps - 24000 / 1001) < 0.02:
        return "24000/1001"
    if abs(fps - round(fps)) < 0.001:
        return str(int(round(fps)))
    return f"{fps:.5f}".rstrip("0").rstrip(".")


def _fps_pts(fps: float) -> str:
    text = _fps_text(fps)
    if "/" in text:
        return f"({text})"
    return text


def _resolve_fps(plan: dict[str, Any], render: dict[str, Any]) -> float:
    configured = render.get("fps", "source")
    if configured not in (None, "", "source", 0, "0"):
        return float(configured)
    from auto_amv.pipeline.probe import probe_media

    rates: list[float] = []
    seen: set[str] = set()
    for clip in plan.get("clips") or []:
        path = str(clip.get("video_path") or "")
        if not path or path in seen or not Path(path).is_file():
            continue
        seen.add(path)
        fps = float(probe_media(Path(path)).get("fps") or 0.0)
        if fps > 1:
            rates.append(fps)
    if rates and max(rates) - min(rates) <= 0.05:
        return rates[0]
    if rates:
        ordered = sorted(rates)
        return ordered[len(ordered) // 2]
    return 24000 / 1001.0


def _deliver_video(
    source: Path,
    dest: Path,
    fps: float,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
    total_frames: int,
) -> Path:
    render_progress.encode(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"fps={_fps_text(fps)},setpts=N/{_fps_pts(fps)}/TB",
            "-an",
            *_encode_flags(video_codec, preset, crf),
            "-r",
            _fps_text(fps),
            "-frames:v",
            str(total_frames),
            "-video_track_timescale",
            "90000",
            str(dest),
        ],
        timeout=timeout,
        frames=total_frames,
        run=run_command,
    )
    return dest


def _subtitle_font_file() -> Optional[str]:
    bundled = bundled_font()
    if bundled is not None:
        return bundled.as_posix()
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path(r"C:\Windows\Fonts\msjh.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
    ]
    for path in candidates:
        if path.exists():
            return path.as_posix()
    return None


def _pad_audio_if_needed(
    audio_path: Path,
    work_dir: Path,
    output_duration: float,
    extra_sec: float,
    timeout: int,
) -> Path:
    from auto_amv.pipeline.probe import probe_media

    audio_duration = float(probe_media(audio_path).get("duration") or 0.0)
    if extra_sec <= 0 and audio_duration + 0.05 >= output_duration:
        return audio_path
    padded = work_dir / "audio_padded.wav"
    pad = max(extra_sec, output_duration - audio_duration, 0.05)
    run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-af",
            f"apad=pad_dur={pad:.3f}",
            "-t",
            f"{output_duration:.3f}",
            str(padded),
        ],
        timeout=timeout,
    )
    return padded


def _append_end_card(
    source: Path,
    work_dir: Path,
    width: int,
    height: int,
    fps: float,
    seconds: float,
    text: str,
    video_codec: str,
    preset: str,
    crf: int,
    timeout: int,
) -> Path:
    card = work_dir / "end_card.mp4"
    frames = max(1, int(round(seconds * fps)))
    font = _subtitle_font_file()
    vf = f"fps={_fps_text(fps)},setsar=1"
    cwd = None
    target = str(card)
    if font:
        safe_font = font.replace(":", r"\:").replace("'", r"\'")
        bundled = bundled_font()
        if bundled is not None:
            # Run beside the font so the install path never enters the filter string.
            safe_font, cwd, target = bundled.name, str(bundled.parent), str(card.resolve())
        safe_text = text.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")
        vf = (
            f"{vf},drawtext=fontfile='{safe_font}':text='{safe_text}':"
            f"fontsize=64:fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2"
        )
    run_command(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:d={seconds:.3f}:r={_fps_text(fps)}",
            "-vf",
            vf,
            "-frames:v",
            str(frames),
            *_encode_flags(video_codec, preset, crf, intra=True),
            "-an",
            target,
        ],
        timeout=timeout,
        **({"cwd": cwd} if cwd else {}),
    )
    joined = work_dir / "video_with_card.mp4"
    _concat_clips(
        [source, card],
        joined,
        work_dir,
        fps,
        video_codec,
        preset,
        crf,
        timeout,
        _video_frames(source, fps) + frames,
    )
    return joined


def _frame_count(path: Path, fps: float) -> int:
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
