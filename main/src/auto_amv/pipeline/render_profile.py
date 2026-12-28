from __future__ import annotations

from typing import Any

CONTAINERS = {"mp4", "mov", "mkv", "webm"}
VIDEO_CODECS = {"libx264", "libx265", "libvpx-vp9"}
AUDIO_CODECS = {"aac", "libopus"}
PRESETS = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"}
FPS_CHOICES = {"source", "23.976", "24", "25", "30", "60"}
RESOLUTIONS = {
    "854x480": (854, 480),
    "1280x720": (1280, 720),
    "1920x1080": (1920, 1080),
}

DEFAULT_RENDER = {
    "width": 1280,
    "height": 720,
    "fps": "source",
    "video_codec": "libx264",
    "audio_codec": "aac",
    "container": "mp4",
    "crf": 18,
    "preset": "medium",
}

CONTAINER_CODECS = {
    "mp4": {"libx264", "libx265"},
    "mov": {"libx264", "libx265"},
    "mkv": {"libx264", "libx265", "libvpx-vp9"},
    "webm": {"libvpx-vp9"},
}
CONTAINER_AUDIO = {
    "mp4": {"aac"},
    "mov": {"aac"},
    "mkv": {"aac", "libopus"},
    "webm": {"libopus"},
}
MIME_TYPES = {
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
    "webm": "video/webm",
}


def even(value: int) -> int:
    number = max(2, int(value))
    return number if number % 2 == 0 else number - 1


def normalize_render(render: dict[str, Any] | None = None) -> dict[str, Any]:
    source = dict(DEFAULT_RENDER)
    source.update(render or {})
    container = str(source.get("container") or "mp4").strip().lower()
    if container not in CONTAINERS:
        container = "mp4"
    video_codec = str(source.get("video_codec") or "libx264").strip()
    if video_codec not in CONTAINER_CODECS[container]:
        video_codec = "libvpx-vp9" if container == "webm" else "libx264"
    audio_codec = str(source.get("audio_codec") or "").strip()
    if audio_codec not in CONTAINER_AUDIO[container]:
        audio_codec = "libopus" if container == "webm" else "aac"
    preset = str(source.get("preset") or "medium").strip().lower()
    if preset not in PRESETS:
        preset = "medium"
    fps = source.get("fps", "source")
    if fps in (None, "", 0, "0"):
        fps = "source"
    fps_text = str(fps).strip().lower()
    if fps_text not in FPS_CHOICES:
        try:
            numeric = float(fps)
        except (TypeError, ValueError):
            fps_text = "source"
        else:
            fps_text = "source" if numeric <= 0 else f"{numeric:g}"
    try:
        crf = int(source.get("crf", 18))
    except (TypeError, ValueError):
        crf = 18
    high = 63 if video_codec == "libvpx-vp9" else 51
    crf = min(high, max(0, crf))
    width = even(int(source.get("width") or 1280))
    height = even(int(source.get("height") or 720))
    width = min(3840, max(2, width))
    height = min(3840, max(2, height))
    return {
        "width": width,
        "height": height,
        "fps": fps_text,
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "container": container,
        "crf": crf,
        "preset": preset,
    }


def output_extension(render: dict[str, Any] | None = None) -> str:
    return str(normalize_render(render)["container"])


def output_mime(render: dict[str, Any] | None = None) -> str:
    return MIME_TYPES[output_extension(render)]


def intermediate_suffix(render: dict[str, Any] | None = None) -> str:
    codec = normalize_render(render)["video_codec"]
    return ".mkv" if codec == "libvpx-vp9" else ".mp4"


def video_encode_args(codec: str, preset: str, crf: int) -> list[str]:
    if codec == "libvpx-vp9":
        cpu_used = {"ultrafast": "5", "superfast": "5", "veryfast": "4", "faster": "3", "fast": "3", "medium": "2", "slow": "1"}.get(
            preset, "2"
        )
        return [
            "-c:v",
            codec,
            "-crf",
            str(crf),
            "-b:v",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            cpu_used,
            "-row-mt",
            "1",
            "-pix_fmt",
            "yuv420p",
        ]
    args = ["-c:v", codec, "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
    if codec == "libx264":
        args.extend(["-bf", "0"])
    if codec == "libx265":
        args.extend(["-tag:v", "hvc1"])
    return args


def audio_encode_args(codec: str) -> list[str]:
    if codec == "libopus":
        return ["-c:a", "libopus", "-b:a", "160k"]
    return ["-c:a", "aac", "-b:a", "192k"]
