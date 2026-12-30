"""Split built packages into downloadable components and write manifest.json.

python packaging/pack_components.py --out <release dir> <AutoAMV dir> [<AutoAMV dir> ...]
Pass a CPU and a CUDA package together to offer both. When their models differ, each kind gets
its own models-cpu or models-cuda component.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import zipfile
from pathlib import Path

KINDS = ("cpu", "cuda")
MODEL_NAMES = ("models", *(f"models-{k}" for k in KINDS))
SPLIT_MODELS_LAUNCHER = "1.5.0"  # first launcher that understands models-<kind>


def find(manifest: dict, name: str, platform: str) -> dict | None:
    return next((c for c in manifest["components"]
                 if c["name"] == name and c["platform"] in (platform, "any")), None)


def kind_of(runtime_id: str) -> str:
    return "cuda" if runtime_id.startswith("cuda") else "cpu"


def models_for(manifest: dict, kind: str, platform: str) -> dict | None:
    """The model set the launcher installs with this kind of runtime."""
    return find(manifest, f"models-{kind}", platform) or find(manifest, "models", platform)


def chosen(manifest: dict, kind: str, platform: str) -> list[dict]:
    """The components the launcher installs, as choose() in install.go picks them."""
    if kind == "cuda" and not find(manifest, "runtime-cuda", platform):
        kind = "cpu"
    found = [find(manifest, f"runtime-{kind}", platform), find(manifest, "app", platform),
             find(manifest, "tools", platform), models_for(manifest, kind, platform)]
    return [c for c in found if c]


def version_key(text: str) -> tuple[int, ...]:
    if not re.fullmatch(r"\d+(\.\d+)*", text or ""):
        return (0,)
    parts = [int(p) for p in text.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def models_problems(manifest: dict) -> list[str]:
    """What would keep the launcher from installing the right models or runtime."""
    problems, seen, split = [], set(), False
    for c in manifest["components"]:
        name, platform = c["name"], c["platform"]
        if name.startswith("models") and name not in MODEL_NAMES:
            problems.append(f"unknown component {name}")
        if name in MODEL_NAMES:
            split = split or name != "models"
            if (name, platform) in seen:
                problems.append(f"{name} is listed twice for {platform}")
            seen.add((name, platform))
        if name.startswith("runtime-") and name != f"runtime-{kind_of(c['id'])}":
            problems.append(f"{name} has the id {c['id']}; only GPU runtime ids start with 'cuda'")
    for c in manifest["components"]:
        if c["name"] in [f"runtime-{k}" for k in KINDS]:
            kind = c["name"].removeprefix("runtime-")
            if not models_for(manifest, kind, c["platform"]):
                problems.append(f"{c['platform']}: no models-{kind} or models for {c['name']}")
    if split and version_key(manifest.get("min_launcher", "")) < version_key(SPLIT_MODELS_LAUNCHER):
        problems.append(f"models-<kind> components need min_launcher {SPLIT_MODELS_LAUNCHER} or newer")
    return problems


def installed_models(home: Path) -> str:
    marker = home / "models" / ".installed"
    return marker.read_text() if marker.is_file() else ""


def tree_digest(root: Path) -> str:
    """Identify the content of a folder, regardless of timestamps."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix()
        if rel == ".installed":
            continue
        if path.is_symlink():
            body = "link:" + os.readlink(path)
        elif path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as source:
                while chunk := source.read(1 << 20):
                    h.update(chunk)
            body = h.hexdigest()
        else:
            continue
        digest.update(f"{rel}\0{body}\n".encode())
    return digest.hexdigest()


def add(archive: zipfile.ZipFile, root: Path) -> int:
    total = 0
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        links = [d for d in dirs if (Path(folder) / d).is_symlink()]
        for name in sorted(files + links):
            path = Path(folder) / name
            arcname = path.relative_to(root).as_posix()
            if arcname == ".installed":
                continue
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                entry = zipfile.ZipInfo(arcname)
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(entry, os.readlink(path))
                continue
            archive.write(path, arcname)
            total += info.st_size
    return total


def pack(root: Path, out: Path, name: str, ident: str, platform: str, part_size: int) -> dict:
    folder = out / platform / name / ident
    folder.mkdir(parents=True, exist_ok=True)
    whole = folder / "whole.zip"
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        installed = add(archive, root)
    digest, size, parts = hashlib.sha256(), 0, []
    with whole.open("rb") as source:
        while True:
            chunk = source.read(min(part_size, 1 << 20))
            if not chunk:
                break
            target = folder / f"{name}-{ident}.zip.{len(parts):03d}"
            parts.append(target.relative_to(out).as_posix())
            written = 0
            with target.open("wb") as part:
                while chunk:
                    part.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    left = min(part_size - written, 1 << 20)
                    chunk = source.read(left) if left else b""
            size += written
    whole.unlink()
    print(f"{name} {ident}: {size >> 20} MiB in {len(parts)} part(s)", flush=True)
    return {"name": name, "id": ident, "platform": platform, "size": size,
            "installed_size": installed, "sha256": digest.hexdigest(), "parts": parts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part-mb", type=int, default=512)
    args = parser.parse_args()
    done, version, packages = {}, "", []
    for home in args.packages:
        ids = json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))
        runtime = home / "components" / "runtime" / ids["runtime"]
        platform = "windows-x64" if (runtime / "python.exe").is_file() else "linux-x64"
        packages.append((home, ids, runtime, platform, kind_of(ids["runtime"])))

    digests = {}
    if len({p[4] for p in packages}) > 1:
        for home, _, _, platform, kind in packages:
            if (platform, kind) not in digests:
                digests[platform, kind] = tree_digest(home / "models")
    split = any((platform, "cpu") in digests and (platform, "cuda") in digests
                and digests[platform, "cpu"] != digests[platform, "cuda"] for platform, _ in digests)

    def models_entry(platform: str, kind: str) -> tuple[str, str, str]:
        if not split:
            return "models", "base", platform
        same = {d for (_, k), d in digests.items() if k == kind}
        return f"models-{kind}", f"{kind}-{digests[platform, kind][:12]}", "any" if len(same) == 1 else platform

    for home, ids, runtime, platform, kind in packages:
        version = version or ids["app"]
        models_name, models_id, models_platform = models_entry(platform, kind)
        for name, ident, root, where in (
                ("app", ids["app"], home / "components" / "app" / ids["app"], platform),
                ("tools", ids["tools"], home / "components" / "tools" / ids["tools"], platform),
                (models_name, models_id, home / "models", models_platform),
                (f"runtime-{kind}", ids["runtime"], runtime, platform)):
            if (where, name) not in done:
                done[where, name] = pack(root, args.out, name, ident, where, args.part_mb << 20)
    manifest = {"version": version, "channel": "stable",
                "min_launcher": SPLIT_MODELS_LAUNCHER if split else "1.0.0",
                "components": list(done.values())}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
