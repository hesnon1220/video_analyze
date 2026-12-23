from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def yolo_weights_path(models_dir: Path) -> Path:
    return Path(models_dir) / "yolov8n.pt"


def detect_capabilities(models_dir: Path) -> dict[str, Any]:
    weights = yolo_weights_path(models_dir)
    yolo_lib = _module_available("ultralytics") and _module_available("torch")
    return {
        "yolo": bool(yolo_lib and weights.exists()),
        "demucs": _module_available("demucs"),
        "character_fallback": True,
        "vocal_band": True,
        "transnet": _module_available("transnetv2"),
        "beat_this": _module_available("beat_this"),
        "songformer": _module_available("songformer"),
        "shot_caption_fallback": True,
        "structure_fallback": True,
    }
