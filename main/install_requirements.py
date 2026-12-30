"""Install backend dependencies without PyAV.

Usage: python install_requirements.py [--gpu]
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args], check=True)


def main() -> None:
    runtime = "requirements-gpu.txt" if "--gpu" in sys.argv[1:] else "requirements-optional.txt"
    lines = (HERE / "requirements-subtitles.txt").read_text(encoding="utf-8").splitlines()
    whisper = [line.strip() for line in lines if line.strip().startswith("faster-whisper")]
    others = [line for line in lines if line.strip() not in whisper]
    with tempfile.TemporaryDirectory() as folder:
        subset = Path(folder) / "requirements.txt"
        subset.write_text("\n".join(others), encoding="utf-8")
        _pip("-r", str(HERE / "requirements.txt"), "-r", str(HERE / runtime), "-r", str(subset))
    # PyAV wheels bundle GPL encoders, and audio is decoded by FFmpeg before recognition.
    _pip("--no-deps", *whisper)


if __name__ == "__main__":
    main()
