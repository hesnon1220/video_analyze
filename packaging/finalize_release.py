"""Check and sign a build, then gather everything to upload in <out>/assets.

python packaging/finalize_release.py <out> --signer <signrelease> [--key <private key>] [--platforms windows-x64 linux-x64]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prototype as proto  # noqa: E402
from build_release import public_keys  # noqa: E402
from pack_components import models_problems, version_key  # noqa: E402

DOWNLOADS = {"windows-x64": "AutoAMV-windows-x64.zip", "linux-x64": "AutoAMV-linux-x64.tar.gz"}
ASSET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def hosted_files(manifest: dict) -> dict[str, tuple[str, int]]:
    found = {}

    def add(name: str, digest: str, size: int) -> None:
        # Components such as models-cpu and models-cuda may share a file, but only the same one.
        if found.setdefault(name, (digest, size)) != (digest, size):
            raise SystemExit(f"{name} is listed with different contents")

    for c in manifest["components"]:
        parts = c.get("parts") or []
        if len(parts) > 1:
            raise SystemExit(f"{c['name']} is split into several parts")
        for name in parts:
            add(name, c["sha256"], c["size"])
        for d in c.get("downloads") or []:
            if "://" not in d["url"]:
                add(d["url"], d["sha256"], d["size"])
            elif not d["url"].startswith("https://"):
                raise SystemExit(f"insecure download: {d['url']}")
    for entry in (manifest.get("launchers") or {}).values():
        add(entry["file"], entry["sha256"], entry["size"])
    return found


def check(out: Path, platforms: list[str]) -> list[Path]:
    server = out / "server"
    manifest = json.loads((server / "manifest.json").read_text(encoding="utf-8"))
    have = {c["platform"] for c in manifest["components"]} - {"any"}
    if have != set(platforms):
        raise SystemExit(f"manifest covers {sorted(have)}, expected {sorted(platforms)}")
    if set(manifest.get("launchers") or {}) != have:
        raise SystemExit("every platform needs a launcher in the manifest")
    needed = manifest.get("min_launcher") or ""
    for platform, entry in manifest["launchers"].items():
        if version_key(entry.get("version", "")) < version_key(needed):
            raise SystemExit(f"{platform} launcher {entry.get('version')} is older than min_launcher {needed}")
    problems = models_problems(manifest)
    if problems:
        raise SystemExit("\n".join(problems))
    files = [server / "manifest.json"]
    for name, (digest, size) in sorted(hosted_files(manifest).items()):
        path = server / name
        if not ASSET.fullmatch(name):
            raise SystemExit(f"release assets need a plain file name: {name}")
        if not path.is_file() or path.stat().st_size != size or proto.sha256(path) != digest:
            raise SystemExit(f"missing or changed: {name}")
        files.append(path)
    for platform in platforms:
        path = out / "download" / DOWNLOADS[platform]
        if not path.is_file():
            raise SystemExit(f"missing: {path}")
        files.append(path)
    return files


def merge(out: Path, other: Path) -> None:
    """Add the platforms built separately in <other> to <out>."""
    mine, theirs = (json.loads((d / "server" / "manifest.json").read_text(encoding="utf-8")) for d in (out, other))
    for field in ("version", "commit", "min_launcher", "data_schema", "notes"):
        if mine.get(field) != theirs.get(field):
            raise SystemExit(f"{other} differs in {field}")
    have = {c["platform"] for c in mine["components"]}
    added = [c for c in theirs["components"] if c["platform"] not in have]
    shared = [sorted((c for c in m["components"] if c["platform"] == "any"), key=lambda c: (c["name"], c["id"]))
              for m in (mine, theirs)]
    if shared[0] != shared[1]:
        raise SystemExit(f"{other} has different shared components")
    launchers = {k: v for k, v in theirs.get("launchers", {}).items() if k not in have}
    for name in hosted_files({"components": added, "launchers": launchers}):
        shutil.copyfile(other / "server" / name, out / "server" / name)
    for platform in launchers:
        shutil.copyfile(other / "download" / DOWNLOADS[platform], out / "download" / DOWNLOADS[platform])
    mine["components"] += added
    mine["launchers"] = {**mine.get("launchers", {}), **launchers}
    (out / "server" / "manifest.json").write_bytes(json.dumps(mine, indent=1, ensure_ascii=False).encode())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--merge", type=Path, nargs="*", default=[], help="builds of other platforms to add")
    parser.add_argument("--signer", type=Path, required=True)
    parser.add_argument("--key", type=Path, help="private key; defaults to ~/.autoamv-signing/release.key")
    parser.add_argument("--platforms", nargs="+", choices=sorted(DOWNLOADS), default=sorted(DOWNLOADS))
    args = parser.parse_args()
    out = args.out.resolve()
    for other in args.merge:
        merge(out, other.resolve())
    files = check(out, args.platforms)

    manifest = out / "server" / "manifest.json"
    signer = str(args.signer.resolve())
    key = ["-key", str(args.key.resolve())] if args.key else []
    subprocess.run([signer, "sign", *key, str(manifest)], check=True)
    if subprocess.run([signer, "verify", "-pub", ",".join(public_keys()), str(manifest)]).returncode:
        (out / "server" / "manifest.json.sig").unlink(missing_ok=True)
        raise SystemExit("the signing key is not listed in release-keys.txt")
    files.append(out / "server" / "manifest.json.sig")

    assets = out / "assets"
    shutil.rmtree(assets, ignore_errors=True)
    assets.mkdir()
    sums = []
    for path in sorted(files, key=lambda p: p.name):
        shutil.copyfile(path, assets / path.name)
        sums.append(f"{proto.sha256(path)}  {path.name}\n")
    proto.write(assets / "SHA256SUMS", "".join(sums))
    print(f"{len(files) + 1} files ready in {assets}")


if __name__ == "__main__":
    main()
