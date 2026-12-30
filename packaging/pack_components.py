"""Split built packages into downloadable components and write manifest.json.

python packaging/pack_components.py --out <release dir> <AutoAMV dir> [<AutoAMV dir> ...]
Pass a CPU and a CUDA package together to offer both.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path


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
    done, version = {}, ""
    for home in args.packages:
        ids = json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))
        runtime = home / "components" / "runtime" / ids["runtime"]
        platform = "windows-x64" if (runtime / "python.exe").is_file() else "linux-x64"
        version = version or ids["app"]
        kind = "runtime-cuda" if ids["runtime"].startswith("cuda") else "runtime-cpu"
        for name, ident, root in (("app", ids["app"], home / "components" / "app" / ids["app"]),
                                  ("tools", ids["tools"], home / "components" / "tools" / ids["tools"]),
                                  ("models", "base", home / "models"),
                                  (kind, ids["runtime"], runtime)):
            if (platform, name) not in done:
                done[platform, name] = pack(root, args.out, name, ident, platform, args.part_mb << 20)
    manifest = {"version": version, "channel": "stable", "min_launcher": "1.0.0",
                "components": list(done.values())}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
