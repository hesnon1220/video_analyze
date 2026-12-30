from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from auto_amv.core.model_features import FEATURES, auto_enabled, feature_mode, parse_mode
from auto_amv.core.portable import replace_file
from auto_amv.core.resources import plan_resources
from auto_amv.core.settings import Settings
from auto_amv.pipeline.capabilities import cuda_available
from auto_amv.pipeline.render_profile import (
    AUDIO_CODECS,
    CONTAINER_AUDIO,
    CONTAINER_CODECS,
    CONTAINERS,
    FPS_CHOICES,
    PRESETS,
    RESOLUTIONS,
    VIDEO_CODECS,
    normalize_render,
)

DIRECTOR_MODES = {"rules", "llm_mcp"}
INSERT_MODES = {"chorus", "energy", "rare"}
SECRET_KEYS = {"api_key", "llm_api_key", "access_token"}
TEXT_LIMIT = 20


class SettingsError(ValueError):
    """Raised when a settings payload is outside the allowed schema."""


def settings_path(settings: Settings) -> Path:
    return settings.output_dir / "settings" / "runtime.json"


def load_overlay(settings: Settings) -> dict[str, Any]:
    path = settings_path(settings)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_overlay(settings: Settings, overlay: dict[str, Any]) -> None:
    path = settings_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8")
    replace_file(temporary, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def effective_llm(settings: Settings, overlay: dict[str, Any] | None = None) -> dict[str, Any]:
    stored = overlay if overlay is not None else load_overlay(settings)
    llm = stored.get("llm") if isinstance(stored.get("llm"), dict) else {}
    api_key = str(llm.get("api_key") or settings.llm_api_key or "")
    mode = str(llm.get("director_mode") or "llm_mcp").strip().lower()
    if mode not in DIRECTOR_MODES:
        mode = "llm_mcp"
    return {
        "api_key": api_key,
        "base_url": str(llm.get("base_url") or settings.llm_base_url or "https://api.openai.com/v1").rstrip("/"),
        "model": str(llm.get("model") or settings.llm_model or "gpt-4o-mini"),
        "director_mode": mode,
        "max_tool_steps": _clamp_int(llm.get("max_tool_steps"), 8, 1, 16),
        "api_key_set": bool(api_key),
    }


def effective_resources(
    settings: Settings,
    overlay: dict[str, Any] | None = None,
    sample: bool = False,
) -> dict[str, Any]:
    stored = overlay if overlay is not None else load_overlay(settings)
    resources = stored.get("resources") if isinstance(stored.get("resources"), dict) else {}
    cpu_threads = resources.get("cpu_threads", settings.cpu_threads)
    enable_gpu = resources.get("enable_gpu", settings.enable_gpu)
    try:
        cpu_threads = int(cpu_threads)
    except (TypeError, ValueError):
        cpu_threads = 0
    return plan_resources(
        cpu_threads=cpu_threads,
        enable_gpu=bool(enable_gpu),
        gpu_available=cuda_available(),
        sample=sample,
    )


def feature_modes(config: dict[str, Any] | None) -> dict[str, str]:
    features = (config or {}).get("features")
    source = {"features": features if isinstance(features, dict) else {}}
    return {name: feature_mode(source, name) for name in FEATURES}


def effective_features(settings: Settings, overlay: dict[str, Any] | None = None) -> dict[str, str]:
    stored = overlay if overlay is not None else load_overlay(settings)
    return feature_modes(apply_pipeline_overlay(settings.pipeline_config(), stored))


def public_settings(settings: Settings) -> dict[str, Any]:
    overlay = load_overlay(settings)
    config = apply_pipeline_overlay(settings.pipeline_config(), overlay)
    llm = effective_llm(settings, overlay)
    resources = effective_resources(settings, overlay, sample=True)
    editing = config.get("editing") or {}
    render = config.get("render") or {}
    refine = config.get("refine") or {}
    weights = refine.get("weights") or {}
    timeline = config.get("timeline_qa") or {}
    oped = config.get("oped") or {}
    rhythm = config.get("rhythm") or {}
    return {
        "llm": {
            "base_url": llm["base_url"],
            "model": llm["model"],
            "api_key_set": llm["api_key_set"],
            "director_mode": llm["director_mode"],
            "max_tool_steps": llm["max_tool_steps"],
        },
        "rhythm": {"beats_per_cut": int(rhythm.get("beats_per_cut") or 0)},
        "editing": {
            "style": str(editing.get("style") or "balanced"),
            "min_clip_length": float(editing.get("min_clip_length") or 0.8),
            "max_clip_length": float(editing.get("max_clip_length") or 8.0),
            "hold_min_sec": float(editing.get("hold_min_sec") or 3.0),
            "hold_target_sec": float(editing.get("hold_target_sec") or 4.0),
            "hold_max_sec": float(editing.get("hold_max_sec") or 5.0),
            "insert_beats": int(editing.get("insert_beats") or 2),
            "insert_group": int(editing.get("insert_group") or 3),
            "insert_mode": str(editing.get("insert_mode") or "chorus"),
            "allow_reuse": bool(editing.get("allow_reuse")),
            "holds_locked": bool(editing.get("holds_locked")),
        },
        "oped": {"enabled": bool(oped.get("enabled", True))},
        "render": {
            **normalize_render(render),
            "crossfade_sec": float(render.get("crossfade_sec") or 0.5),
            "crossfade_handle_sec": float(render.get("crossfade_handle_sec") or 3.0),
            "end_card_sec": float(render.get("end_card_sec") or 0.0),
            "end_card_text": str(render.get("end_card_text") or "自動剪歌姬"),
            "burn_subtitles": bool(render.get("burn_subtitles")),
            "subtitle_size": int(render.get("subtitle_size") or 56),
            "subtitle_margin": int(render.get("subtitle_margin") or 48),
        },
        "refine": {
            "enabled": bool(refine.get("enabled", True)),
            "max_rounds": int(refine.get("max_rounds") or 5),
            "min_delta": float(refine.get("min_delta") or 0.004),
            "weights": {
                "rhythm": float(weights.get("rhythm") or 0.35),
                "continuity": float(weights.get("continuity") or 0.25),
                "color": float(weights.get("color") or 0.25),
                "spectrum": float(weights.get("spectrum") or 0.15),
            },
        },
        "timeline_qa": {
            "enabled": bool(timeline.get("enabled", True)),
            "flash_max_frames": int(timeline.get("flash_max_frames") or 4),
            "beat_tolerance_sec": float(timeline.get("beat_tolerance_sec") or 0.08),
        },
        "resources": {
            "cpu_threads": int(resources["cpu_threads"]),
            "enable_gpu": bool(resources["enable_gpu"]),
            "logical_cpus": int(resources["logical_cpus"]),
            "quota": int(resources["quota"]),
            "cpu_percent": float(resources["cpu_percent"]),
            "worker_threads": int(resources["worker_threads"]),
            "gpu_available": bool(resources["gpu_available"]),
            "gpu_enabled": bool(resources["gpu_enabled"]),
        },
        "features": feature_modes(config),
        "features_auto": {name: auto_enabled(name, bool(resources["gpu_enabled"])) for name in FEATURES},
    }


def apply_settings_update(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SettingsError("設定內容必須是物件")
    _reject_unknown(
        payload,
        {"llm", "rhythm", "editing", "oped", "render", "refine", "timeline_qa", "resources", "features", "clear_api_key"},
    )
    overlay = load_overlay(settings)
    if payload.get("clear_api_key"):
        llm = dict(overlay.get("llm") or {})
        llm["api_key"] = ""
        overlay["llm"] = llm
    if "llm" in payload:
        overlay["llm"] = _merge_llm(settings, overlay.get("llm") or {}, payload.get("llm") or {})
    for section in ("rhythm", "editing", "oped", "render", "refine", "timeline_qa"):
        if section in payload:
            overlay[section] = _merge_section(section, overlay.get(section) or {}, payload.get(section) or {})
    if "editing" in payload:
        editing = dict(overlay.get("editing") or {})
        editing["holds_locked"] = True
        overlay["editing"] = editing
    if "resources" in payload:
        overlay["resources"] = _merge_resources(overlay.get("resources") or {}, payload.get("resources") or {})
    if "features" in payload:
        current = overlay.get("features") if isinstance(overlay.get("features"), dict) else {}
        incoming = payload.get("features")
        overlay["features"] = _merge_features(current, {} if incoming is None else incoming)
    save_overlay(settings, overlay)
    return public_settings(settings)


def reset_settings(settings: Settings) -> dict[str, Any]:
    path = settings_path(settings)
    if path.exists():
        path.unlink()
    return public_settings(settings)


def apply_pipeline_overlay(config: dict[str, Any], overlay: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = deepcopy(config)
    stored = overlay or {}
    for section in ("rhythm", "editing", "oped", "render", "refine", "timeline_qa", "subtitles"):
        values = stored.get(section)
        if not isinstance(values, dict):
            continue
        merged.setdefault(section, {})
        if section == "refine" and isinstance(values.get("weights"), dict):
            merged[section].setdefault("weights", {})
            merged[section]["weights"].update(values["weights"])
            values = {key: value for key, value in values.items() if key != "weights"}
        merged[section].update(values)
    features = stored.get("features")
    if isinstance(features, dict):
        # Stored as text so that an explicit "off" is never mistaken for a legacy false.
        modes = {name: parse_mode(features[name]) for name in FEATURES if name in features}
        modes = {name: mode for name, mode in modes.items() if mode is not None}
        if modes:
            current = merged.get("features")
            merged["features"] = {**(current if isinstance(current, dict) else {}), **modes}
    return merged


def apply_job_params(config: dict[str, Any], params: dict[str, Any] | None) -> dict[str, Any]:
    if not params:
        return config
    cleaned = validate_job_params(params)
    return apply_pipeline_overlay(config, cleaned)


def validate_job_params(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise SettingsError("工作參數必須是物件")
    _reject_unknown(params, {"rhythm", "editing", "oped", "render", "refine", "timeline_qa", "subtitles"})
    cleaned: dict[str, Any] = {}
    for section in ("rhythm", "editing", "oped", "render", "refine", "timeline_qa", "subtitles"):
        if section in params:
            cleaned[section] = _merge_section(section, {}, params.get(section) or {})
    if "editing" in cleaned:
        hold_keys = {
            "hold_min_sec",
            "hold_target_sec",
            "hold_max_sec",
            "insert_beats",
            "insert_group",
            "insert_mode",
            "max_clip_length",
        }
        if hold_keys.intersection(cleaned["editing"]):
            cleaned["editing"]["holds_locked"] = True
    return cleaned


def validate_base_url(url: str, development: bool) -> str:
    text = str(url or "").strip().rstrip("/")
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise SettingsError("LLM 位址格式不正確")
    if parsed.query or parsed.fragment or ".." in parsed.path:
        raise SettingsError("LLM 位址格式不正確")
    host = (parsed.hostname or "").lower()
    local_hosts = {"127.0.0.1", "localhost", "host.docker.internal"}
    if parsed.scheme == "http" and not (development and host in local_hosts):
        raise SettingsError("LLM 位址必須使用 HTTPS")
    if not development and host in local_hosts:
        raise SettingsError("正式環境不能連到本機 LLM 位址")
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
        parts = [int(item) for item in host.split(".")]
        private = (
            parts[0] == 10
            or parts[0] == 127
            or (parts[0] == 192 and parts[1] == 168)
            or (parts[0] == 172 and 16 <= parts[1] <= 31)
            or parts[0] == 169 and parts[1] == 254
            or parts[0] == 0
        )
        if private and not (development and host == "127.0.0.1"):
            raise SettingsError("LLM 位址不能指向內部位址")
    return text


def _merge_features(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise SettingsError("分析模型設定必須是物件")
    _reject_unknown(incoming, set(FEATURES))
    merged = dict(current)
    for name, value in incoming.items():
        mode = parse_mode(value)
        if mode is None:
            raise SettingsError("分析模型只能設為自動、開啟或關閉")
        merged[name] = mode
    return merged


def _merge_resources(current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise SettingsError("運算資源設定必須是物件")
    _reject_unknown(incoming, {"cpu_threads", "enable_gpu"})
    merged = dict(current)
    if "cpu_threads" in incoming:
        merged["cpu_threads"] = _require_int(incoming.get("cpu_threads"), 0, 64, "CPU 核心數")
    if "enable_gpu" in incoming:
        merged["enable_gpu"] = bool(incoming.get("enable_gpu"))
    return merged


def _merge_llm(settings: Settings, current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise SettingsError("LLM 設定必須是物件")
    _reject_unknown(incoming, {"base_url", "model", "api_key", "director_mode", "max_tool_steps"})
    merged = dict(current)
    if "base_url" in incoming:
        merged["base_url"] = validate_base_url(str(incoming.get("base_url") or ""), not settings.is_production)
    if "model" in incoming:
        model = str(incoming.get("model") or "").strip()
        if not model or len(model) > 80 or not re.fullmatch(r"[A-Za-z0-9._:/-]+", model):
            raise SettingsError("模型名稱不正確")
        merged["model"] = model
    if "api_key" in incoming:
        api_key = str(incoming.get("api_key") or "").strip()
        if api_key:
            if len(api_key) > 512 or any(ord(char) < 32 for char in api_key):
                raise SettingsError("API Key 格式不正確")
            merged["api_key"] = api_key
    if "director_mode" in incoming:
        mode = str(incoming.get("director_mode") or "").strip().lower()
        if mode not in DIRECTOR_MODES:
            raise SettingsError("不支援的導演模式")
        merged["director_mode"] = mode
    if "max_tool_steps" in incoming:
        merged["max_tool_steps"] = _require_int(incoming.get("max_tool_steps"), 1, 16, "工具步數")
    return merged


def _merge_section(section: str, current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise SettingsError(f"{section} 設定必須是物件")
    merged = dict(current)
    if section == "rhythm":
        _reject_unknown(incoming, {"beats_per_cut"})
        if "beats_per_cut" in incoming:
            merged["beats_per_cut"] = _require_int(incoming.get("beats_per_cut"), 0, 16, "每段拍數")
    elif section == "editing":
        _reject_unknown(
            incoming,
            {
                "style",
                "min_clip_length",
                "max_clip_length",
                "hold_min_sec",
                "hold_target_sec",
                "hold_max_sec",
                "insert_beats",
                "insert_group",
                "insert_mode",
                "allow_reuse",
                "holds_locked",
            },
        )
        if "style" in incoming:
            style = str(incoming.get("style") or "").strip().lower()
            if style not in {"balanced", "fast", "dense", "lyrical", "character"}:
                raise SettingsError("不支援的剪輯風格")
            merged["style"] = style
        for key, low, high in (
            ("min_clip_length", 0.4, 4.0),
            ("max_clip_length", 2.0, 12.0),
            ("hold_min_sec", 1.0, 8.0),
            ("hold_target_sec", 1.0, 8.0),
            ("hold_max_sec", 1.0, 8.0),
        ):
            if key in incoming:
                merged[key] = _require_float(incoming.get(key), low, high, key)
        if "insert_beats" in incoming:
            merged["insert_beats"] = _require_int(incoming.get("insert_beats"), 1, 4, "穿插拍數")
        if "insert_group" in incoming:
            merged["insert_group"] = _require_int(incoming.get("insert_group"), 1, 6, "穿插組數")
        if "insert_mode" in incoming:
            mode = str(incoming.get("insert_mode") or "").strip().lower()
            if mode not in INSERT_MODES:
                raise SettingsError("不支援的穿插模式")
            merged["insert_mode"] = mode
        if "allow_reuse" in incoming:
            merged["allow_reuse"] = bool(incoming.get("allow_reuse"))
        hold_min = float(merged.get("hold_min_sec") or current.get("hold_min_sec") or 3.0)
        hold_target = float(merged.get("hold_target_sec") or current.get("hold_target_sec") or 4.0)
        hold_max = float(merged.get("hold_max_sec") or current.get("hold_max_sec") or 5.0)
        if not hold_min <= hold_target <= hold_max:
            raise SettingsError("停留秒數必須符合最短、目標、最長的順序")
    elif section == "oped":
        _reject_unknown(incoming, {"enabled"})
        if "enabled" in incoming:
            merged["enabled"] = bool(incoming.get("enabled"))
    elif section == "render":
        _reject_unknown(
            incoming,
            {
                "crossfade_sec",
                "crossfade_handle_sec",
                "end_card_sec",
                "end_card_text",
                "burn_subtitles",
                "subtitle_output",
                "subtitle_size",
                "subtitle_margin",
                "width",
                "height",
                "fps",
                "video_codec",
                "audio_codec",
                "container",
                "crf",
                "preset",
                "fit_mode",
                "video_bitrate",
                "audio_bitrate",
            },
        )
        if "fit_mode" in incoming:
            if incoming["fit_mode"] not in {"pad", "crop", "blur"}:
                raise SettingsError("不支援的畫面適配方式")
            merged["fit_mode"] = incoming["fit_mode"]
        if "video_bitrate" in incoming:
            bitrate = _require_int(incoming["video_bitrate"], 0, 100000, "影像位元率")
            if bitrate and bitrate < 200:
                raise SettingsError("影像位元率需介於 200 到 100000 kbps")
            merged["video_bitrate"] = bitrate
        if "audio_bitrate" in incoming:
            bitrate = _require_int(incoming["audio_bitrate"], 0, 320, "音訊位元率")
            if bitrate and bitrate < 64:
                raise SettingsError("音訊位元率需介於 64 到 320 kbps")
            merged["audio_bitrate"] = bitrate
        if "crossfade_sec" in incoming:
            merged["crossfade_sec"] = _require_float(incoming.get("crossfade_sec"), 0.0, 1.5, "疊化秒數")
        if "crossfade_handle_sec" in incoming:
            merged["crossfade_handle_sec"] = _require_float(incoming.get("crossfade_handle_sec"), 0.5, 3.0, "疊化餘裕")
        if "end_card_sec" in incoming:
            merged["end_card_sec"] = _require_float(incoming.get("end_card_sec"), 0.0, 8.0, "片尾秒數")
        if "end_card_text" in incoming:
            text = str(incoming.get("end_card_text") or "").strip()
            if not text or len(text) > TEXT_LIMIT or any(ord(char) < 32 for char in text):
                raise SettingsError("片尾文字不正確")
            merged["end_card_text"] = text
        if "burn_subtitles" in incoming:
            merged["burn_subtitles"] = bool(incoming.get("burn_subtitles"))
            if "subtitle_output" not in incoming and "subtitle_output" in merged:
                merged["subtitle_output"] = "burn" if merged["burn_subtitles"] else "none"
        if "subtitle_output" in incoming:
            mode = incoming.get("subtitle_output")
            if mode not in {"burn", "embed", "none"}:
                raise SettingsError("不支援的字幕輸出方式")
            merged["subtitle_output"] = mode
            merged["burn_subtitles"] = mode == "burn"
        if "subtitle_size" in incoming:
            merged["subtitle_size"] = _require_int(incoming.get("subtitle_size"), 18, 96, "字幕大小")
        if "subtitle_margin" in incoming:
            merged["subtitle_margin"] = _require_int(incoming.get("subtitle_margin"), 12, 160, "字幕邊距")
        if "width" in incoming:
            merged["width"] = _require_int(incoming.get("width"), 360, 3840, "寬度")
        if "height" in incoming:
            merged["height"] = _require_int(incoming.get("height"), 360, 3840, "高度")
        if "width" in incoming or "height" in incoming:
            width = int(merged.get("width") or 1280)
            height = int(merged.get("height") or 720)
            if width * height > 3840 * 2160:
                raise SettingsError("輸出解析度不可超過 4K 的像素總數")
        if "fps" in incoming:
            fps = str(incoming.get("fps") or "source").strip().lower()
            if fps not in FPS_CHOICES:
                try:
                    numeric_fps = float(fps)
                except ValueError:
                    raise SettingsError("不支援的幀率") from None
                if not 1 <= numeric_fps <= 120:
                    raise SettingsError("幀率需介於 1 到 120 fps")
                fps = f"{numeric_fps:g}"
            merged["fps"] = fps
        if "container" in incoming:
            container = str(incoming.get("container") or "").strip().lower()
            if container not in CONTAINERS:
                raise SettingsError("不支援的檔案格式")
            merged["container"] = container
        if "video_codec" in incoming:
            codec = str(incoming.get("video_codec") or "").strip()
            if codec not in VIDEO_CODECS:
                raise SettingsError("不支援的影像編碼")
            merged["video_codec"] = codec
        if "audio_codec" in incoming:
            codec = str(incoming.get("audio_codec") or "").strip()
            if codec not in AUDIO_CODECS:
                raise SettingsError("不支援的音訊編碼")
            merged["audio_codec"] = codec
        if "crf" in incoming:
            high = 63 if str(merged.get("video_codec") or "") == "libvpx-vp9" else 51
            merged["crf"] = _require_int(incoming.get("crf"), 0, high, "壓縮率")
        if "preset" in incoming:
            preset = str(incoming.get("preset") or "").strip().lower()
            if preset not in PRESETS:
                raise SettingsError("不支援的編碼速度")
            merged["preset"] = preset
        output_keys = ("width", "height", "fps", "video_codec", "audio_codec", "container", "crf", "preset")
        if any(key in incoming for key in output_keys):
            normalized = normalize_render(merged)
            container = str(normalized["container"])
            if "video_codec" in incoming and incoming.get("video_codec") not in CONTAINER_CODECS[container]:
                raise SettingsError("這個檔案格式不支援目前的影像編碼")
            if "audio_codec" in incoming and incoming.get("audio_codec") not in CONTAINER_AUDIO[container]:
                raise SettingsError("這個檔案格式不支援目前的音訊編碼")
            if "container" in incoming:
                if normalized["video_codec"] not in CONTAINER_CODECS[container]:
                    raise SettingsError("這個檔案格式不支援目前的影像編碼")
                if normalized["audio_codec"] not in CONTAINER_AUDIO[container]:
                    raise SettingsError("這個檔案格式不支援目前的音訊編碼")
            for key in output_keys:
                merged[key] = normalized[key]
    elif section == "refine":
        _reject_unknown(incoming, {"enabled", "max_rounds", "min_delta", "weights"})
        if "enabled" in incoming:
            merged["enabled"] = bool(incoming.get("enabled"))
        if "max_rounds" in incoming:
            merged["max_rounds"] = _require_int(incoming.get("max_rounds"), 1, 8, "調整輪數")
        if "min_delta" in incoming:
            merged["min_delta"] = _require_float(incoming.get("min_delta"), 0.0, 0.1, "收斂門檻")
        if "weights" in incoming:
            weights = incoming.get("weights") or {}
            if not isinstance(weights, dict):
                raise SettingsError("適配權重必須是物件")
            _reject_unknown(weights, {"rhythm", "continuity", "color", "spectrum"})
            current_weights = dict(merged.get("weights") or {})
            for key in ("rhythm", "continuity", "color", "spectrum"):
                if key in weights:
                    current_weights[key] = _require_float(weights.get(key), 0.0, 1.0, key)
            if current_weights and abs(sum(current_weights.values()) - 1.0) > 0.02:
                raise SettingsError("適配權重總和必須接近 1")
            merged["weights"] = current_weights
    elif section == "subtitles":
        from auto_amv.pipeline.subtitles import validate_settings

        try:
            merged.update(validate_settings(incoming))
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
    elif section == "timeline_qa":
        _reject_unknown(incoming, {"enabled", "flash_max_frames", "beat_tolerance_sec"})
        if "enabled" in incoming:
            merged["enabled"] = bool(incoming.get("enabled"))
        if "flash_max_frames" in incoming:
            merged["flash_max_frames"] = _require_int(incoming.get("flash_max_frames"), 1, 8, "閃畫面幀數")
        if "beat_tolerance_sec" in incoming:
            merged["beat_tolerance_sec"] = _require_float(incoming.get("beat_tolerance_sec"), 0.02, 0.25, "拍點容許")
    return merged


def _reject_unknown(payload: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise SettingsError("包含不支援的設定欄位")
    if SECRET_KEYS & set(payload) - {"api_key"}:
        raise SettingsError("包含不支援的設定欄位")


def _require_int(value: Any, low: int, high: int, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{label} 必須是整數") from exc
    if number < low or number > high:
        raise SettingsError(f"{label} 超出允許範圍")
    return number


def _require_float(value: Any, low: float, high: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"{label} 必須是數字") from exc
    if number < low or number > high:
        raise SettingsError(f"{label} 超出允許範圍")
    return round(number, 4)


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))
