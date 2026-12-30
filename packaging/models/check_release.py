"""Check that the model files named in model_catalog.json are ready or published.

python packaging/models/check_release.py <folder named models-N>   before uploading
python packaging/models/check_release.py --online [--full]         after publishing

--online compares sizes, and the SHA-256 digests GitHub reports when `gh` is available.
--full downloads every file and hashes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_prototype as proto  # noqa: E402
from build_release import REPO_SLUG  # noqa: E402

ASSET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
REQUIRED = ("NOTICE.txt", "SHA256SUMS")


def wanted(catalog: dict) -> dict[str, dict[str, tuple[str, int]]]:
    """{release: {file: (sha256, size)}}"""
    found: dict[str, dict] = {}
    for entry in catalog.values():
        for group in ("torch", "onnx", "shared"):
            for item in entry.get(group) or []:
                if item.get("release"):
                    files = found.setdefault(item["release"], {})
                    value = (item["sha256"], item["size"])
                    if files.setdefault(item["file"], value) != value:
                        raise SystemExit(f"{item['file']} is listed with different contents")
    return found


def check_local(folder: Path, files: dict[str, tuple[str, int]]) -> list[str]:
    present = {p.name for p in folder.iterdir()}
    problems = [f"missing {name}" for name in (*REQUIRED, *files) if name not in present]
    problems += [f"{name}: GitHub would rename this file" for name in present if not ASSET.fullmatch(name)]
    if "SHA256SUMS" not in present:
        return problems
    listed = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    problems += [f"{name} is not in SHA256SUMS" for name in sorted(present - set(listed) - {"SHA256SUMS"})]
    problems += [f"missing {name}" for name in sorted(set(listed) - present - set(files))]
    for name in sorted(present & set(listed)):
        path = folder / name
        digest, size = proto.sha256(path), path.stat().st_size
        if digest != listed[name]:
            problems.append(f"{name} does not match SHA256SUMS")
        if name in files and (digest, size) != files[name]:
            problems.append(f"{name} does not match model_catalog.json")
        if size >= 2 << 30:
            problems.append(f"{name} exceeds the 2 GiB limit of GitHub release files")
    if "NOTICE.txt" in present:
        notice = (folder / "NOTICE.txt").read_text(encoding="utf-8")
        problems += [f"missing {name}" for name in re.findall(r"\(([^()\s]+-LICENSE\.txt)\)", notice)
                     if name not in present]
    return problems


def github_digests(release: str) -> dict[str, str]:
    try:
        done = subprocess.run(["gh", "api", f"repos/{REPO_SLUG}/releases/tags/{release}"],
                              capture_output=True, encoding="utf-8", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if done.returncode:
        return {}
    assets = json.loads(done.stdout).get("assets") or []
    return {a["name"]: a["digest"].removeprefix("sha256:") for a in assets
            if (a.get("digest") or "").startswith("sha256:")}


def fetch(url: str, full: bool) -> tuple[int, str]:
    headers = {"User-Agent": "auto-amv-check", "Accept-Encoding": "identity"}
    if not full:
        headers["Range"] = "bytes=0-0"
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if not full:
                    total = (response.headers.get("Content-Range") or "").rpartition("/")[2] \
                        or response.headers.get("Content-Length") or "-1"
                    return int(total), ""
                digest, size = hashlib.sha256(), 0
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    digest.update(chunk)
                    size += len(chunk)
                return size, digest.hexdigest()
        except OSError as exc:
            # A release that was just published can take a moment to appear.
            if attempt == 3 or (getattr(exc, "code", 0) == 404 and attempt):
                raise
            attempt += 1
            time.sleep(3 * attempt)


def check_online(release: str, files: dict[str, tuple[str, int]], full: bool, base: str) -> list[str]:
    digests = {} if full or base != proto.MODEL_BASE_URL else github_digests(release)
    problems = []
    for name, (digest, size) in sorted(files.items()):
        url = f"{base}/{release}/{name}"
        try:
            got, hashed = fetch(url, full)
        except OSError as exc:
            problems.append(f"{url}: {exc}")
            continue
        hashed = hashed or digests.get(name, "")
        if got != size:
            problems.append(f"{url}: size {got}, expected {size}")
        elif hashed and hashed != digest:
            problems.append(f"{url}: content does not match model_catalog.json")
        else:
            print(f"  ok  {name} ({'sha256' if hashed else 'size only'})", flush=True)
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--base", default=proto.MODEL_BASE_URL, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if bool(args.folder) == args.online or (args.full and not args.online):
        parser.error("give either a folder or --online [--full]")
    releases = wanted(proto.read_catalog(proto.REPO / "main"))
    problems = []
    if args.online:
        proto.use_certifi()
        for release, files in sorted(releases.items()):
            print(f"{release}: {len(files)} files")
            problems += check_online(release, files, args.full, args.base.rstrip("/"))
    else:
        folder = args.folder.resolve()
        if not folder.is_dir() or folder.name not in releases:
            raise SystemExit(f"{folder} must be a folder named {' or '.join(sorted(releases))}")
        print(f"{folder.name}: {len(releases[folder.name])} files used by the catalog")
        problems = check_local(folder, releases[folder.name])
    if problems:
        raise SystemExit("\n".join(problems))
    print("MODELS OK")


if __name__ == "__main__":
    main()
