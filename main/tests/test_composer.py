from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from auto_amv.pipeline.composer import cleanup_render_intermediates, render_edit
from auto_amv.pipeline.probe import probe_media


pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _color_video(path: Path, color: str, seconds: float, rate: str = "24") -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x180:d={seconds}:r={rate}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _tone(path: Path, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_render_edit_keeps_planned_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "red", 3.0)
    _tone(audio, 2.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "source_start": 0.4,
                "source_duration": 1.0,
                "transition": "cut",
            },
            {
                "index": 1,
                "video_path": str(source),
                "source_start": 1.6,
                "source_duration": 1.0,
                "transition": "fade",
            },
        ]
    }
    output = tmp_path / "out.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": 30, "preset": "ultrafast", "crf": 28}},
        allowed_roots=[tmp_path],
    )
    info = probe_media(output)
    assert info.get("width") == 320
    assert info.get("height") == 180
    assert abs(float(info["duration"]) - 2.0) < 0.12
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 2.0) < 0.05
    for index, planned in enumerate((1.0, 1.0)):
        clip = probe_media(tmp_path / "render" / f"clip_{index:04d}.mp4")
        assert abs(float(clip["duration"]) - planned) < 0.05


def test_render_edit_follows_timeline_frame_boundaries(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "blue", 3.0)
    _tone(audio, 1.254)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 1.254,
                "source_start": 0.2,
                "source_duration": 1.254,
                "transition": "cut",
            }
        ]
    }
    output = tmp_path / "timed.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": 30, "preset": "ultrafast", "crf": 28}},
        allowed_roots=[tmp_path],
    )
    clip = probe_media(tmp_path / "render" / "clip_0000.mp4")
    expected = round(1.254 * 30) / 30
    assert abs(float(clip["duration"]) - expected) < 0.02
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - expected) < 0.02


def test_render_edit_writes_sidecar_subtitles_without_burning(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "green", 2.0)
    _tone(audio, 1.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 1.0,
                "source_start": 0.2,
                "source_duration": 1.0,
                "transition": "cut",
            }
        ]
    }
    output = tmp_path / "out.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": 30, "preset": "ultrafast", "crf": 28, "burn_subtitles": False}},
        allowed_roots=[tmp_path],
        lyrics=[{"start": 0.0, "end": 1.0, "text": "測試字幕"}],
    )
    sidecar = tmp_path / "out.ass"
    assert sidecar.exists()
    assert "測試字幕" in sidecar.read_text(encoding="utf-8")
    assert not (tmp_path / "render" / "video_sub.mp4").exists()


def test_cross_dissolve_keeps_timeline_duration(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "red", 6.0)
    _tone(audio, 2.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 1.0,
                "source_start": 0.8,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 6.0,
                "transition": "cut",
            },
            {
                "index": 1,
                "video_path": str(source),
                "timeline_start": 1.0,
                "timeline_end": 2.0,
                "source_start": 3.0,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 6.0,
                "transition": "dissolve",
            },
        ]
    }
    output = tmp_path / "xfade.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": 30, "preset": "ultrafast", "crf": 28, "crossfade_handle_sec": 3.0}},
        allowed_roots=[tmp_path],
    )
    info = probe_media(output)
    assert abs(float(info["duration"]) - 2.0) < 0.08
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 2.0) < 0.05


def test_cross_dissolve_sequence_keeps_exact_frames(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "red", 12.0)
    _tone(audio, 4.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 1.0,
                "source_start": 1.0,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 12.0,
                "transition": "cut",
            },
            {
                "index": 1,
                "video_path": str(source),
                "timeline_start": 1.0,
                "timeline_end": 2.0,
                "source_start": 3.0,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 12.0,
                "transition": "dissolve",
            },
            {
                "index": 2,
                "video_path": str(source),
                "timeline_start": 2.0,
                "timeline_end": 3.0,
                "source_start": 5.0,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 12.0,
                "transition": "cut",
            },
            {
                "index": 3,
                "video_path": str(source),
                "timeline_start": 3.0,
                "timeline_end": 4.0,
                "source_start": 7.0,
                "source_duration": 1.0,
                "window_start": 0.0,
                "window_end": 12.0,
                "transition": "dissolve",
            },
        ]
    }
    output = tmp_path / "xfade-seq.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": 30, "preset": "ultrafast", "crf": 28, "crossfade_handle_sec": 3.0}},
        allowed_roots=[tmp_path],
    )
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 4.0) < 0.05
    info = probe_media(output)
    assert abs(float(info["duration"]) - 4.0) < 0.08


def test_render_edit_dissolves_fractional_source_fps(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "blue", 8.0, rate="24000/1001")
    _tone(audio, 4.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 2.0,
                "source_start": 1.0,
                "source_duration": 2.0,
                "window_start": 0.0,
                "window_end": 8.0,
                "transition": "cut",
            },
            {
                "index": 1,
                "video_path": str(source),
                "timeline_start": 2.0,
                "timeline_end": 4.0,
                "source_start": 4.0,
                "source_duration": 2.0,
                "window_start": 0.0,
                "window_end": 8.0,
                "transition": "dissolve",
            },
        ]
    }
    output = tmp_path / "ntsc-dissolve.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={
            "render": {
                "width": 320,
                "height": 180,
                "fps": "source",
                "preset": "ultrafast",
                "crf": 28,
                "crossfade_handle_sec": 3.0,
                "crossfade_sec": 0.5,
            }
        },
        allowed_roots=[tmp_path],
    )
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 4.0) < 0.08
    info = probe_media(output)
    assert abs(float(info["fps"]) - (24000 / 1001)) < 0.02
    assert abs(float(info["duration"]) - 4.0) < 0.12


def test_render_edit_concats_fractional_source_fps(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "red", 4.0, rate="24000/1001")
    _tone(audio, 3.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 1.5,
                "source_start": 0.2,
                "source_duration": 1.5,
                "transition": "cut",
            },
            {
                "index": 1,
                "video_path": str(source),
                "timeline_start": 1.5,
                "timeline_end": 3.0,
                "source_start": 2.0,
                "source_duration": 1.5,
                "transition": "cut",
            },
        ]
    }
    output = tmp_path / "ntsc.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": "source", "preset": "ultrafast", "crf": 28}},
        allowed_roots=[tmp_path],
    )
    info = probe_media(output)
    assert abs(float(info["fps"]) - (24000 / 1001)) < 0.02
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 3.0) < 0.08


def test_render_edit_keeps_source_frame_rate(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "red", 3.0)
    _tone(audio, 2.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "source_start": 0.2,
                "source_duration": 2.0,
                "transition": "cut",
            }
        ]
    }
    output = tmp_path / "source-fps.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={"render": {"width": 320, "height": 180, "fps": "source", "preset": "ultrafast", "crf": 28}},
        allowed_roots=[tmp_path],
    )
    info = probe_media(output)
    assert abs(float(info["fps"]) - 24.0) < 0.05
    assert abs(float(info["duration"]) - 2.0) < 0.12


def test_render_edit_appends_end_card(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    audio = tmp_path / "song.wav"
    _color_video(source, "blue", 3.0)
    _tone(audio, 2.0)
    plan = {
        "clips": [
            {
                "index": 0,
                "video_path": str(source),
                "timeline_start": 0.0,
                "timeline_end": 2.0,
                "source_start": 0.2,
                "source_duration": 2.0,
                "transition": "cut",
            }
        ]
    }
    output = tmp_path / "card.mp4"
    render_edit(
        plan=plan,
        audio_path=audio,
        work_dir=tmp_path / "render",
        output_path=output,
        config={
            "render": {
                "width": 320,
                "height": 180,
                "fps": 30,
                "preset": "ultrafast",
                "crf": 28,
                "end_card_sec": 5.0,
                "end_card_text": "自動剪歌姬",
            }
        },
        allowed_roots=[tmp_path],
    )
    info = probe_media(output)
    assert abs(float(info["duration"]) - 7.0) < 0.15
    joined = probe_media(tmp_path / "render" / "video_only.mp4")
    assert abs(float(joined["duration"]) - 7.0) < 0.08


def test_cleanup_render_intermediates_keeps_rewrite_files(tmp_path: Path) -> None:
    render = tmp_path / "render"
    render.mkdir()
    (render / "video_only.mp4").write_bytes(b"keep-video")
    (render / "lyrics.ass").write_text("keep-ass", encoding="utf-8")
    (render / "clip_0000.mp4").write_bytes(b"clip")
    (render / "xfade_0001.mp4").write_bytes(b"xfade")
    (render / "piece_0001.mp4").write_bytes(b"piece")
    (render / "video_with_card.mp4").write_bytes(b"card")
    removed = cleanup_render_intermediates(render)
    assert removed == 4
    assert (render / "video_only.mp4").read_bytes() == b"keep-video"
    assert (render / "lyrics.ass").read_text(encoding="utf-8") == "keep-ass"
    assert not (render / "clip_0000.mp4").exists()
    assert not (render / "xfade_0001.mp4").exists()
