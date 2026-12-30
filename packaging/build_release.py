"""Create an online release: a tiny download for users and a manifest for the launcher.

python packaging/build_release.py --out <dir> --cache <dir> --frontend <dist> --launcher <exe> [--runtime cpu cuda]

Run it on the target platform. <out>/download holds what users receive. <out>/server holds what
the release host serves: the application, a few small files and manifest.json. Python, packages,
FFmpeg, Electron, fonts and models are fetched by the launcher from their publishers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prototype as proto  # noqa: E402
from pack_components import pack  # noqa: E402

PLATFORM = "windows-x64" if proto.WINDOWS else "linux-x64"
MIN_LAUNCHER = "1.1.0"
NOTO = "https://raw.githubusercontent.com/notofonts/noto-cjk/"
WHISPER = "https://huggingface.co/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/"

# dest: (url, size, sha256)
FONTS = {
    "fonts/NotoSansCJK-Regular.ttc": (NOTO + "Sans2.004/Sans/OTC/NotoSansCJK-Regular.ttc", 19484784,
                                      "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"),
    "fonts/NotoSansCJK-Bold.ttc": (NOTO + "Sans2.004/Sans/OTC/NotoSansCJK-Bold.ttc", 20050760,
                                   "faa5f3656a78b2e2d450d27fe8382c778bc2b6bb5ea29c986664a6a435056ceb"),
    "fonts/NotoSerifCJK-Regular.ttc": (NOTO + "Serif2.003/Serif/OTC/NotoSerifCJK-Regular.ttc", 26411360,
                                       "5d9c31a059600193c9d7968a998bde886ccdc77e934006ad243b41794c496a7d"),
    "fonts/NotoSerifCJK-Bold.ttc": (NOTO + "Serif2.003/Serif/OTC/NotoSerifCJK-Bold.ttc", 27397052,
                                    "1505ee3b9c0890fae6302ee0e9c6fd74d690f4a55a6ace1d9944f3f6352d622d"),
    "fonts/Outfit.ttf": (proto.OUTFIT[0], 110884,
                         "fc7287273e66929776e2ba54f144fe699080bec29f61bf649d70d871468aeade"),
}
MODELS = {
    "yolox_nano.onnx": ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
                        3659407, proto.MODELS["yolox_nano.onnx"]),
    "UVR-MDX-NET-Voc_FT.onnx": ("https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
                                "UVR-MDX-NET-Voc_FT.onnx", 66762490, proto.MODELS["UVR-MDX-NET-Voc_FT.onnx"]),
}
for _name, _size, _sum in (
        ("config.json", 2309, "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"),
        ("tokenizer.json", 2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        ("vocabulary.txt", 459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        ("model.bin", 145217532, "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9")):
    MODELS[f"auto_lyrics/faster-whisper-base/{_name}"] = (WHISPER + _name, _size, _sum)


def files(table: dict) -> list[dict]:
    return [{"url": url, "sha256": digest, "size": size, "format": "file", "dest": dest}
            for dest, (url, size, digest) in table.items()]


class RemoteFile(io.RawIOBase):
    """Seekable view of a remote file, enough to read a zip directory."""

    BLOCK = 256 << 10

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        _, self.size = self._range("bytes=0-0")
        self.tail_at = max(0, self.size - 65536)
        self.tail, _ = self._range(f"bytes={self.tail_at}-{self.size - 1}")

    def _range(self, spec: str):
        request = urllib.request.Request(self.url, headers={"Range": spec, "User-Agent": "auto-amv-build"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise OSError(f"no range support: {self.url}")
                    return response.read(), int(response.headers["Content-Range"].rsplit("/", 1)[1])
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if end <= self.pos:
            return 0
        if self.pos >= self.tail_at:
            data = self.tail[self.pos - self.tail_at:end - self.tail_at]
        else:
            # Zip directories sit at the end, so extend the cached tail backwards.
            start = max(0, min(self.pos, self.tail_at - self.BLOCK))
            chunk, _ = self._range(f"bytes={start}-{self.tail_at - 1}")
            self.tail_at, self.tail = start, chunk + self.tail
            data = self.tail[self.pos - start:end - start]
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def measure_wheel(url: str, digest: str, known: dict) -> tuple[int, int]:
    if digest not in known:
        remote = RemoteFile(url)
        with zipfile.ZipFile(io.BufferedReader(remote, 1 << 16)) as wheel:
            known[digest] = [remote.size, sum(i.file_size for i in wheel.infolist())]
    return tuple(known[digest])


def unpacked(archive: Path) -> int:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            return sum(i.file_size for i in z.infolist())
    with tarfile.open(archive) as t:
        return sum(m.size for m in t)


def upstream(cache: Path, kind: str, **extra) -> tuple[dict, int]:
    url, digest = proto.SOURCES[kind]
    archive = proto.fetch(cache, kind)
    form = "zip" if url.endswith(".zip") else "tarxz" if url.endswith(".xz") else "targz"
    return {"url": url, "sha256": digest, "size": archive.stat().st_size, "format": form, **extra}, unpacked(archive)


def hosted(server: Path, name: str, content: dict[str, bytes]) -> tuple[dict, int]:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(content):
            info = zipfile.ZipInfo(path, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, content[path])
    body = buffer.getvalue()
    digest = hashlib.sha256(body).hexdigest()
    rel = f"{PLATFORM}/extra/{name}-{digest[:12]}.zip"
    (server / rel).parent.mkdir(parents=True, exist_ok=True)
    (server / rel).write_bytes(body)
    return {"url": rel, "sha256": digest, "size": len(body), "format": "zip"}, sum(map(len, content.values()))


def component(name: str, prefix: str, items: list[tuple[dict, int]], platform: str = PLATFORM, **extra) -> dict:
    downloads = [d for d, _ in items]
    identity = hashlib.sha256(json.dumps([downloads, extra], sort_keys=True).encode()).hexdigest()
    return {"name": name, "id": f"{prefix}-{identity[:12]}", "platform": platform,
            "size": sum(d["size"] for d in downloads), "installed_size": sum(n for _, n in items),
            "sha256": identity, "downloads": downloads, **extra}


def resolve_wheels(python: Path, main: Path, gpu: bool, work: Path) -> list[tuple[str, str]]:
    wanted = proto.requirements(main, gpu)
    whisper = [w for w in wanted if w.startswith("faster-whisper")]
    found = {}
    for group, flags in (([w for w in wanted if w not in whisper], []), (whisper, ["--no-deps"])):
        report = work / "report.json"
        subprocess.run([str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "install", "-q",
                        "--dry-run", "--ignore-installed", "--only-binary", ":all:", "--report", str(report),
                        *flags, *group], check=True)
        for entry in json.loads(report.read_text(encoding="utf-8"))["install"]:
            info = entry["download_info"]
            digest = info.get("archive_info", {}).get("hashes", {}).get("sha256")
            if not digest or not info["url"].startswith("https://") or not info["url"].endswith(".whl"):
                raise SystemExit(f"cannot pin {info['url']}")
            found[info["url"]] = digest
    return sorted(found.items())


def runtime_component(kind, python, main, cache, server, work, known) -> dict:
    items = [upstream(cache, "python")]
    items[0][0]["strip"] = 1
    wheels = resolve_wheels(python, main, kind == "cuda", work)
    print(f"measuring {len(wheels)} wheels for {kind}", flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda w: measure_wheel(*w, known), wheels))
    for url, digest in wheels:
        size, installed = measure_wheel(url, digest, known)
        entry = {"url": url, "sha256": digest, "size": size, "format": "wheel"}
        if "onnxruntime" in url:
            # TensorRT is never used and would look for libraries on the host.
            entry["exclude"] = ["onnxruntime/capi/onnxruntime_providers_tensorrt",
                                "onnxruntime/capi/libonnxruntime_providers_tensorrt"]
        items.append((entry, installed))
    if proto.WINDOWS:
        system = Path(os.environ["SYSTEMROOT"]) / "System32"
        dlls = {n: (system / n).read_bytes() for n in proto.VC_RUNTIME if (system / n).is_file()}
        items.append(hosted(server, "vcruntime", dlls))
    return component(f"runtime-{kind}", kind, items, compile=True)


def tools_component(cache: Path, server: Path) -> dict:
    keep = ["bin/", "LICENSE.txt"] if proto.WINDOWS else ["bin/", "lib/", "LICENSE.txt"]
    ffmpeg = upstream(cache, "ffmpeg", dest="ffmpeg", strip=1, include=keep,
                      exclude=["bin/ffplay", "lib/pkgconfig/"])
    shell = upstream(cache, "electron", dest="shell", exclude=["resources/default_app.asar"])
    code = {f"shell/resources/app/{p.name}": p.read_bytes() for p in (proto.HERE / "shell").iterdir()}
    return component("tools", "tools", [ffmpeg, shell, *[(d, d["size"]) for d in files(FONTS)],
                                        hosted(server, "shell", code)])


def user_download(out: Path, launcher: Path) -> Path:
    """The only file users download: the launcher and two text files."""
    start = "AutoAMV.exe" if proto.WINDOWS else "autoamv"
    newline = "\r\n" if proto.WINDOWS else "\n"
    readme = (f"自動剪歌姬\n\n執行 {start}。第一次開啟時可選擇檔案存放位置，之後會自動從網路下載所需元件。\n"
              "日後可在「設定 > 存放位置」變更。\n"
              f"命令列可加上 --storage <資料夾> 指定位置。\n"
              "若此版本已設定錯誤回報，發生錯誤時會自動把錯誤內容傳給維護者，可在「設定 > 錯誤回報」關閉。\n\n"
              "移除時刪除這個資料夾；若曾選擇其他存放位置，也一併刪除該資料夾。\n")
    content = {start: (launcher.read_bytes(), 0o755),
               "README.txt": (readme.replace("\n", newline).encode(), 0o644)}
    if (proto.REPO / "LICENSE").is_file():
        content["LICENSE.txt"] = ((proto.REPO / "LICENSE").read_bytes(), 0o644)
    folder = out / "download"
    folder.mkdir(parents=True, exist_ok=True)
    if proto.WINDOWS:
        target = folder / f"AutoAMV-{PLATFORM}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for name, (body, _) in content.items():
                z.writestr(f"AutoAMV/{name}", body)
        return target
    target = folder / f"AutoAMV-{PLATFORM}.tar.gz"
    with tarfile.open(target, "w:gz") as t:
        for name, (body, mode) in content.items():
            info = tarfile.TarInfo(f"AutoAMV/{name}")
            info.size, info.mode = len(body), mode
            t.addfile(info, io.BytesIO(body))
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("out", "cache", "frontend", "launcher"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--main", type=Path, default=proto.REPO / "main")
    parser.add_argument("--runtime", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    args = parser.parse_args()
    proto.use_certifi()
    out, cache = args.out.resolve(), args.cache.resolve()
    server = out / "server"
    server.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    sizes = cache / "wheel-sizes.json"
    known = json.loads(sizes.read_text()) if sizes.is_file() else {}
    init = (args.main / "src" / "auto_amv" / "__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__ = "(.+?)"', init).group(1)

    with tempfile.TemporaryDirectory(dir=cache) as temp:
        work = Path(temp)
        proto.extract(proto.fetch(cache, "python"), work)
        python = proto.python_exe(work / "python")
        proto.build_app(args.main, args.frontend, work / "app", work / "python")
        shutil.rmtree(server / PLATFORM, ignore_errors=True)
        built = [pack(work / "app", server, "app", version, PLATFORM, 512 << 20), tools_component(cache, server),
                 component("models", "base", [(d, d["size"]) for d in files(MODELS)], platform="any")]
        try:
            for kind in args.runtime:
                built.append(runtime_component(kind, python, args.main, cache, server, work, known))
        finally:
            sizes.write_text(json.dumps(known))

    manifest_path = server / "manifest.json"
    kept = []
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        kept = [c for c in old["components"] if c["platform"] not in (PLATFORM, "any")]
    manifest = {"version": version, "channel": "stable", "min_launcher": MIN_LAUNCHER, "components": kept + built}
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for c in built:
        own = c["size"] if "parts" in c else sum(d["size"] for d in c["downloads"] if "://" not in d["url"])
        print(f"{c['name']}: {c['size'] >> 20} MiB download, {own / 2**20:.1f} MiB from the release host")
    print("built", user_download(out, args.launcher))


if __name__ == "__main__":
    main()
