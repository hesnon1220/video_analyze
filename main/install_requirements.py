"""Install backend dependencies without PyAV.

Usage: python install_requirements.py [--gpu]
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urljoin

HERE = Path(__file__).resolve().parent
# PyPI carries only the CPU build of PyTorch for Windows. Keep in step with packaging/build_prototype.py.
TORCH_CUDA = "cu132"
TORCH_INDEX = f"https://download.pytorch.org/whl/{TORCH_CUDA}/torch/"


def _pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args], check=True)


def _torch_wheel(version: str) -> str:
    """Address of the CUDA build of PyTorch for this interpreter."""
    request = urllib.request.Request(TORCH_INDEX, headers={"User-Agent": "auto-amv-build"})
    with urllib.request.urlopen(request, timeout=60) as response:
        page = response.read().decode("utf-8")
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    wanted = f"torch-{version}+{TORCH_CUDA}-{tag}-{tag}-win_amd64.whl"
    for link in re.findall(r'href="([^"]+)"', page):
        url = urljoin(TORCH_INDEX, html.unescape(link))
        if url.startswith("https://") and unquote(url.split("#")[0].rsplit("/", 1)[1]) == wanted:
            return url
    raise SystemExit(f"{wanted} is not listed at {TORCH_INDEX}")


def _gpu_requirements() -> list[str]:
    lines = (HERE / "requirements-gpu.txt").read_text(encoding="utf-8").splitlines()
    if sys.platform != "win32":
        return lines
    out = []
    for line in lines:
        found = re.fullmatch(r"torch\s*==\s*([0-9][0-9A-Za-z.]*)", line.split("#")[0].strip())
        # A direct address keeps every other package on PyPI.
        out.append(f"torch @ {_torch_wheel(found.group(1))}" if found else line)
    return out


def main() -> None:
    gpu = "--gpu" in sys.argv[1:]
    runtime = _gpu_requirements() if gpu else \
        (HERE / "requirements-optional.txt").read_text(encoding="utf-8").splitlines()
    lines = (HERE / "requirements-subtitles.txt").read_text(encoding="utf-8").splitlines()
    whisper = [line.strip() for line in lines if line.strip().startswith("faster-whisper")]
    others = [line for line in lines if line.strip() not in whisper]
    with tempfile.TemporaryDirectory() as folder:
        subset = Path(folder) / "requirements.txt"
        subset.write_text("\n".join([*runtime, *others]), encoding="utf-8")
        _pip("-r", str(HERE / "requirements.txt"), "-r", str(subset))
    # PyAV wheels bundle GPL encoders, and audio is decoded by FFmpeg before recognition.
    _pip("--no-deps", *whisper)


if __name__ == "__main__":
    main()
