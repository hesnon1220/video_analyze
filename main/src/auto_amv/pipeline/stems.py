from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from auto_amv.pipeline.probe import MediaProbeError, run_command

logger = logging.getLogger(__name__)


def isolate_vocals(
    audio_path: Path,
    work_dir: Path,
    enabled: bool,
    timeout_sec: int = 900,
    enable_gpu: bool = True,
) -> Optional[Path]:
    if not enabled:
        return None
    output_dir = work_dir / "stems"
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.rglob("vocals.wav"))
    if existing:
        return existing[0]
    devices = ["cuda", "cpu"] if enable_gpu and _cuda_available() else ["cpu"]
    last_error = ""
    for device in devices:
        try:
            run_command(
                [
                    sys.executable,
                    "-m",
                    "demucs",
                    "--two-stems",
                    "vocals",
                    "-n",
                    "htdemucs",
                    "-d",
                    device,
                    "-o",
                    str(output_dir),
                    str(audio_path),
                ],
                timeout=timeout_sec,
            )
            last_error = ""
            break
        except MediaProbeError as exc:
            last_error = str(exc)
            logger.warning("vocal isolation on %s failed: %s", device, exc)
    if last_error:
        logger.warning("vocal isolation unavailable, fallback to mix: %s", last_error)
        return None

    matches = sorted(output_dir.rglob("vocals.wav"))
    if not matches:
        logger.warning("vocal isolation finished without a vocals track, fallback to mix")
        return None
    return matches[0]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False
