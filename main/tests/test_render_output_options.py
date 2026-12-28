import shutil
import subprocess
from pathlib import Path

import pytest

from auto_amv.core.runtime_config import SettingsError, validate_job_params
from auto_amv.pipeline import composer
from auto_amv.pipeline.probe import probe_media
from auto_amv.pipeline.scene_detector import trim_scene_tails


def test_automatic_scene_tails_are_trimmed_once():
    scenes = [
        {"id": 0, "start_time": 1.0, "end_time": 4.0, "duration": 3.0},
        {"id": 1, "start_time": 4.0, "end_time": 4.6, "duration": 0.6},
    ]
    trimmed = trim_scene_tails(scenes, {})
    assert [item["end_time"] for item in trimmed] == [3.5, 4.4]
    assert trimmed[0]["detected_end_time"] == 4.0
    assert trim_scene_tails(trimmed, {}) == trimmed
    assert scenes[0]["end_time"] == 4.0


def test_output_options_validation():
    result = validate_job_params(
        {
            "render": {
                "container": "mov",
                "width": 1080,
                "height": 1920,
                "fps": "50",
                "fit_mode": "blur",
                "video_bitrate": 4000,
                "audio_bitrate": 128,
            }
        }
    )
    assert result["render"]["height"] == 1920
    assert result["render"]["fps"] == "50"
    with pytest.raises(SettingsError):
        validate_job_params({"render": {"fit_mode": "stretch"}})
    with pytest.raises(SettingsError):
        validate_job_params({"render": {"container": "webm", "video_codec": "libx264"}})


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
@pytest.mark.parametrize(
    "container,video_codec,audio_codec,fit_mode",
    [
        ("mp4", "libx264", "aac", "crop"),
        ("mov", "libx264", "aac", "blur"),
        ("webm", "libvpx-vp9", "libopus", "pad"),
    ],
)
def test_custom_output_formats(tmp_path: Path, container, video_codec, audio_codec, fit_mode):
    source = tmp_path / "source.mp4"
    audio = tmp_path / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:d=4:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", str(audio)],
        check=True,
        capture_output=True,
    )
    clips = [
        {
            "index": index,
            "video_path": str(source),
            "timeline_start": float(index),
            "timeline_end": float(index + 1),
            "source_start": 0.5 + index * 1.5,
            "source_duration": 1.0,
            "window_start": 0.0,
            "window_end": 4.0,
            "transition": "cut" if index == 0 else "dissolve",
        }
        for index in range(2)
    ]
    output = tmp_path / f"out.{container}"
    composer.render_edit(
        {"clips": clips},
        audio,
        tmp_path / "render",
        output,
        {
            "render": {
                "container": container,
                "video_codec": video_codec,
                "audio_codec": audio_codec,
                "width": 180,
                "height": 320,
                "fps": "25",
                "preset": "ultrafast",
                "fit_mode": fit_mode,
                "video_bitrate": 800,
                "audio_bitrate": 128,
            }
        },
        [tmp_path],
    )
    info = probe_media(output)
    assert (info["width"], info["height"]) == (180, 320)
    assert abs(float(info["fps"]) - 25) < 0.01
    assert abs(float(info["duration"]) - 2.0) < 0.15


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_short_clip_is_padded_to_expected_frames(tmp_path: Path):
    path = tmp_path / "clip_0000.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=160x90:r=24", "-frames:v", "21", "-c:v", "libx264", str(path)],
        check=True,
        capture_output=True,
    )
    composer._ensure_frames(path, 24, 24, "libx264", "ultrafast", 28, 60, "clip 0")
    assert composer._video_frames(path, 24) == 24
