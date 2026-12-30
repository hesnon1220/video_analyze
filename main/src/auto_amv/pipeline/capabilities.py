from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from auto_amv.pipeline import inference


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def cuda_available() -> bool:
    return inference.cuda_available()


def detect_capabilities(models_dir: Path) -> dict[str, Any]:
    from auto_amv.pipeline.stems import onnx_model_directories

    folders = onnx_model_directories({"runtime": {"models_dir": str(models_dir)}})
    # The keys keep their historical names so existing clients continue to work.
    return {
        "yolo": inference.model_available(inference.DETECTOR_MODEL, folders),
        "demucs": inference.model_available(inference.SEPARATOR_MODEL, folders),
        "cuda": cuda_available(),
        "character_fallback": True,
        "vocal_band": True,
        "transnet": _module_available("transnetv2"),
        "beat_this": _module_available("beat_this"),
        "songformer": _module_available("songformer"),
        "shot_caption_fallback": True,
        "structure_fallback": True,
    }
