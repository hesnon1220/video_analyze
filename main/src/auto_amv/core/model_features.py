"""Switches for the analysis models: auto, on or off."""
from __future__ import annotations

from typing import Any, Optional

MODES = ("auto", "on", "off")
# name: (enabled by auto on the GPU, enabled by auto on the CPU)
FEATURES = {
    "text_detect": (True, True),
    "beat_this": (True, True),
    "transnet": (True, False),
    "semantic": (True, False),
}
# Earlier versions wrote these as false in every project snapshot without offering a choice.
_LEGACY = {"transnet", "beat_this"}


def parse_mode(value: Any) -> Optional[str]:
    """Normalize a user-supplied value, or None when it is invalid."""
    if isinstance(value, bool):
        return "on" if value else "off"
    text = str(value or "").strip().lower()
    return text if text in MODES else None


def feature_mode(config: Optional[dict[str, Any]], name: str) -> str:
    features = (config or {}).get("features") or {}
    value = features.get(name, "auto")
    if value is False and name in _LEGACY:
        return "auto"
    return parse_mode(value) or "auto"


def auto_enabled(name: str, gpu: bool) -> bool:
    on_gpu, on_cpu = FEATURES[name]
    return on_gpu if gpu else on_cpu


def feature_enabled(config: Optional[dict[str, Any]], name: str, gpu: bool) -> bool:
    mode = feature_mode(config, name)
    return auto_enabled(name, gpu) if mode == "auto" else mode == "on"
