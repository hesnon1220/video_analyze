from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from auto_amv.core.project_io import read_json, strip_secrets
from auto_amv.core.runtime_config import (
    SettingsError,
    apply_job_params,
    apply_pipeline_overlay,
    load_overlay,
    validate_job_params,
)
from auto_amv.pipeline.styles import apply_style

SECTIONS = ("rhythm", "editing", "oped", "render", "refine", "timeline_qa", "subtitles")


def snapshot_config(settings: Any) -> dict[str, Any]:
    config = apply_pipeline_overlay(settings.pipeline_config(), load_overlay(settings))
    return {
        key: strip_secrets(deepcopy(value))
        for key, value in config.items()
        if key not in {"runtime", "llm", "resources"}
    }


def default_project_settings(snapshot: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    allowed = {
        "oped": ("enabled",),
        "render": (
            "crossfade_sec",
            "crossfade_handle_sec",
            "end_card_sec",
            "end_card_text",
            "burn_subtitles",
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
        ),
        "refine": ("enabled", "max_rounds", "min_delta", "weights"),
        "timeline_qa": ("enabled", "flash_max_frames", "beat_tolerance_sec"),
    }
    for section, keys in allowed.items():
        values = snapshot.get(section) or {}
        selected = {key: deepcopy(values[key]) for key in keys if key in values}
        if selected:
            params[section] = selected
    editing = snapshot.get("editing") or {}
    if editing.get("holds_locked"):
        params["editing"] = {
            key: deepcopy(editing[key])
            for key in (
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
            )
            if key in editing
        }
    return {
        "beats_per_cut": int((snapshot.get("rhythm") or {}).get("beats_per_cut") or 0),
        "use_character": True,
        "use_vocals": False,
        "params": params,
    }


def new_project_settings(snapshot: dict[str, Any]) -> dict[str, Any]:
    from auto_amv.pipeline.subtitles import DEFAULTS

    result = default_project_settings(snapshot)
    subtitles = deepcopy(DEFAULTS)
    render = snapshot.get("render") or {}
    # Respect a customized global legacy size; otherwise use the larger default.
    legacy = int(render.get("subtitle_size") or 56)
    if legacy != 56:
        width = float(render.get("width") or 1280)
        height = float(render.get("height") or 720)
        subtitles["size"] = max(24, min(200, int(round(legacy * 1080 / max(1, min(width, height))))))
    result["params"]["subtitles"] = subtitles
    return result


def merge_project_settings(current: dict[str, Any], incoming: Any) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise SettingsError("專案設定必須是物件")
    unknown = set(incoming) - {"beats_per_cut", "use_character", "use_vocals", "params"}
    if unknown:
        raise SettingsError("包含不支援的專案設定欄位")
    result = deepcopy(current)
    if "beats_per_cut" in incoming:
        value = incoming["beats_per_cut"]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 16:
            raise SettingsError("beats_per_cut 超出允許範圍")
        result["beats_per_cut"] = value
        if "rhythm" in (result.get("params") or {}):
            result["params"]["rhythm"]["beats_per_cut"] = value
    for key in ("use_character", "use_vocals"):
        if key in incoming:
            if not isinstance(incoming[key], bool):
                raise SettingsError(f"{key} 必須是布林值")
            result[key] = incoming[key]
    if "params" in incoming:
        params = incoming["params"]
        if not isinstance(params, dict):
            raise SettingsError("工作參數必須是物件")
        merged = deepcopy(result.get("params") or {})
        for section, values in params.items():
            if section not in SECTIONS or not isinstance(values, dict):
                raise SettingsError("工作參數未通過檢查")
            target = dict(merged.get(section) or {})
            for key, value in values.items():
                if key == "weights" and isinstance(value, dict) and isinstance(target.get(key), dict):
                    target[key] = {**target[key], **value}
                else:
                    target[key] = deepcopy(value)
            if section == "render" and "burn_subtitles" in values and "subtitle_output" not in values and "subtitle_output" in target:
                target["subtitle_output"] = "burn" if values["burn_subtitles"] else "none"
            merged[section] = target
        result["params"] = validate_job_params(merged)
        render_params = result["params"].get("render") or {}
        if render_params.get("subtitle_output") == "embed":
            container = render_params.get("container")
            if container is not None and container != "mkv":
                if (incoming.get("params") or {}).get("render", {}).get("subtitle_output") == "embed":
                    raise SettingsError("只有 MKV 可以封裝字幕軌")
                render_params["subtitle_output"] = "none"
                render_params["burn_subtitles"] = False
        rhythm_params = result["params"].get("rhythm") or {}
        if "beats_per_cut" in (params.get("rhythm") or {}) and "beats_per_cut" not in incoming:
            result["beats_per_cut"] = int(rhythm_params["beats_per_cut"])
    return result


def build_project_config(
    snapshot: dict[str, Any],
    edit_mode: str,
    project_settings: dict[str, Any],
    features: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    beats = int(project_settings.get("beats_per_cut") or 0)
    config = apply_style(deepcopy(snapshot), edit_mode, beats)
    params = deepcopy(project_settings.get("params") or {})
    # The project's edit mode is authoritative.
    if isinstance(params.get("editing"), dict):
        params["editing"].pop("style", None)
    try:
        config = apply_job_params(config, params)
    except SettingsError:
        # Legacy snapshots may contain values outside newer validation rules.
        config = apply_pipeline_overlay(config, params)
    if features is not None:
        # Analysis models follow the current global settings, whatever the snapshot recorded.
        config = apply_pipeline_overlay(config, {"features": features})
    return config


def job_snapshot(directory: Path) -> Optional[dict[str, Any]]:
    value = read_json(directory / "pipeline_snapshot.json")
    return value if isinstance(value, dict) else None
