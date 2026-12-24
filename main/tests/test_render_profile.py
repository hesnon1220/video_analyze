from auto_amv.pipeline.render_profile import (
    audio_encode_args,
    normalize_render,
    output_extension,
    output_mime,
    video_encode_args,
)


def test_normalize_render_keeps_defaults() -> None:
    profile = normalize_render({})
    assert profile["width"] == 1280
    assert profile["height"] == 720
    assert profile["fps"] == "source"
    assert profile["video_codec"] == "libx264"
    assert profile["container"] == "mp4"
    assert profile["crf"] == 18
    assert output_extension(profile) == "mp4"
    assert output_mime(profile) == "video/mp4"


def test_normalize_render_repairs_webm_codecs() -> None:
    profile = normalize_render({"container": "webm", "video_codec": "libx264", "audio_codec": "aac", "crf": 80})
    assert profile["video_codec"] == "libvpx-vp9"
    assert profile["audio_codec"] == "libopus"
    assert profile["crf"] == 63
    assert output_extension(profile) == "webm"


def test_video_encode_args_follow_codec() -> None:
    x264 = video_encode_args("libx264", "medium", 18)
    assert "-preset" in x264
    assert "-bf" in x264
    vp9 = video_encode_args("libvpx-vp9", "medium", 32)
    assert "-deadline" in vp9
    assert "-preset" not in vp9
    assert audio_encode_args("libopus")[1] == "libopus"
