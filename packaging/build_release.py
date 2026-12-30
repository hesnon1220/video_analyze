"""Create an online release: a tiny download for users and a manifest for the launcher.

python packaging/build_release.py --out <dir> --cache <dir> --frontend <dist> --launcher <exe> [--tag v4.0.0] [--runtime cpu cuda]
python packaging/build_release.py ... --dev --model-source <dir holding <release>/<file>>

Run it on the target platform. <out>/download holds what users receive. <out>/server holds what
the release host serves: the application, a few small files and manifest.json. Python, packages,
FFmpeg, Electron, fonts and models are fetched by the launcher from their publishers.
Files in <out>/server sit side by side because GitHub release assets cannot have folders.
Python packages come from packaging/locks, so rebuilding keeps the same runtime.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import ipaddress
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from urllib.parse import urlparse
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prototype as proto  # noqa: E402
from pack_components import KINDS, models_problems, pack, version_key  # noqa: E402

PLATFORM = "windows-x64" if proto.WINDOWS else "linux-x64"
MIN_LAUNCHER = "1.5.0"
LOCKS = proto.LOCKS
NOTES = proto.HERE / "release-notes"
MAX_NOTES = 4000
TAG = re.compile(r"v(\d+\.\d+\.\d+(?:-([0-9A-Za-z]+)(?:\.[0-9A-Za-z]+)*)?)")
REPO_SLUG = "hesnon1220/video_analyze"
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


def component(name: str, prefix: str, items: list[tuple[dict, int]], platform: str = PLATFORM, **extra) -> dict:
    downloads = [d for d, _ in items]
    identity = hashlib.sha256(json.dumps([downloads, extra], sort_keys=True).encode()).hexdigest()
    return {"name": name, "id": f"{prefix}-{identity[:12]}", "platform": platform,
            "size": sum(d["size"] for d in downloads), "installed_size": sum(n for _, n in items),
            "sha256": identity, "downloads": downloads, **extra}


def resolve_wheels(python: Path, main: Path, gpu: bool, work: Path) -> list[tuple[str, str]]:
    wanted = proto.requirements(main, gpu)
    whisper = [w for w in wanted if w.startswith("faster-whisper")]
    group, pinned = proto.pip_requirements([w for w in wanted if w not in whisper])
    known = {proto.wheel_name(url): (url, digest) for url, digest in pinned.items()}
    found = {}
    for group, flags in ((group, []), (whisper, ["--no-deps"])):
        report = work / "report.json"
        subprocess.run([str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "install", "-q",
                        "--dry-run", "--ignore-installed", "--only-binary", ":all:", "--report", str(report),
                        *flags, *group], check=True)
        for entry in json.loads(report.read_text(encoding="utf-8"))["install"]:
            info = entry["download_info"]
            url = info["url"].split("#")[0]
            digest = info.get("archive_info", {}).get("hashes", {}).get("sha256")
            if proto.wheel_name(url) in known:
                url, expected = known[proto.wheel_name(url)]
                if digest and digest != expected:
                    raise SystemExit(f"checksum mismatch: {url}")
                digest = expected
            if not digest or not url.startswith("https://") or not url.endswith(".whl"):
                raise SystemExit(f"cannot pin {url}")
            found[url] = digest
    proto.check_wheels(list(found), gpu)
    return sorted(found.items())


def lock_path(kind: str) -> Path:
    return LOCKS / f"{PLATFORM}-{kind}.json"


def locked_wheels(kind, python, main, work, known, relock=False) -> list[dict]:
    """The tested set of wheels. Upstream releases must not silently change what users download."""
    path, wanted = lock_path(kind), proto.requirements(main, kind == "cuda")
    if not relock:
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run with --relock")
        lock = json.loads(path.read_text(encoding="utf-8"))
        if lock["python"] != proto.PY_VER or lock["requirements"] != wanted:
            raise SystemExit(f"requirements changed since {path.name} was written; run with --relock")
        proto.check_wheels([w["url"] for w in lock["wheels"]], kind == "cuda")
        return lock["wheels"]
    wheels = resolve_wheels(python, main, kind == "cuda", work)
    print(f"measuring {len(wheels)} wheels for {kind}", flush=True)
    with ThreadPoolExecutor(6) as pool:
        sizes = list(pool.map(lambda w: measure_wheel(*w, known), wheels))
    every = [{"url": url, "sha256": digest, "size": size, "installed_size": installed}
             for (url, digest), (size, installed) in zip(wheels, sizes)]
    found = [w for w in every if not proto.unused_wheel(w["url"])]
    dropped = [{"name": proto.wheel_name(w["url"]), "size": w["size"], "installed_size": w["installed_size"]}
               for w in every if proto.unused_wheel(w["url"])]
    lock = {"python": proto.PY_VER, "requirements": wanted, "wheels": found}
    if dropped:
        lock["dropped"] = dropped
    proto.write(path, json.dumps(lock, indent=1) + "\n")
    print("wrote", path)
    return found


def runtime_component(kind, python, main, cache, work, known, relock=False) -> dict:
    items = [upstream(cache, "python")]
    items[0][0]["strip"] = 1
    for wheel in locked_wheels(kind, python, main, work, known, relock):
        url, digest, size, installed = (wheel[k] for k in ("url", "sha256", "size", "installed_size"))
        entry = {"url": url, "sha256": digest, "size": size, "format": "wheel"}
        if "onnxruntime" in url:
            # TensorRT is never used and would look for libraries on the host.
            entry["exclude"] = ["onnxruntime/capi/onnxruntime_providers_tensorrt",
                                "onnxruntime/capi/libonnxruntime_providers_tensorrt"]
        items.append((entry, installed))
    if proto.WINDOWS:
        url, digest = proto.VC_REDIST
        entry = {"url": url, "sha256": digest, "size": proto.fetch(cache, "vcredist").stat().st_size,
                 "format": "vcredist", "include": list(proto.vc_names(kind == "cuda"))}
        items.append((entry, sum(map(len, proto.vc_runtime(cache, kind == "cuda").values()))))
    return component(f"runtime-{kind}", kind, items, compile=True)


def shell_code(dev: bool) -> dict[str, bytes]:
    """Window code ships with the application, so changing it does not replace Electron."""
    code = {}
    for p in (proto.HERE / "shell").iterdir():
        text = p.read_text(encoding="utf-8")
        if not dev:
            text = re.sub(r"[ \t]*// <dev-only>.*?// </dev-only>\n", "", text, flags=re.S)
            if "selftest" in text:
                raise SystemExit(f"development code left in {p.name}")
        code[f"shell/{p.name}"] = text.encode()
    return code


def tools_component(cache: Path) -> dict:
    keep = ["bin/", "LICENSE.txt"] if proto.WINDOWS else ["bin/", "lib/", "LICENSE.txt"]
    ffmpeg = upstream(cache, "ffmpeg", dest="ffmpeg", strip=1, include=keep,
                      exclude=["bin/ffplay", "lib/pkgconfig/"])
    # Electron refuses to start without resources/default_app.asar, even when given an app path.
    shell = upstream(cache, "electron", dest="shell")
    return component("tools", "tools", [ffmpeg, shell, *[(d, d["size"]) for d in files(FONTS)]])


def model_base(url: str) -> str:
    """The launcher accepts HTTPS, or plain HTTP from this machine."""
    url = url.rstrip("/")
    parsed = urlparse(url)
    try:
        local = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        local = False
    if not parsed.hostname or not (parsed.scheme == "https" or (parsed.scheme == "http" and local)):
        raise SystemExit("--model-base-url must be an https:// or http://127.0.0.1:<port> address")
    return url


def host_file(source: Path, target: Path, digest: str) -> None:
    if target.is_file() and target.stat().st_size == source.stat().st_size and proto.sha256(target) == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def models_components(catalog: dict, server: Path, source: Path | None = None, base: str = "") -> list[dict]:
    """One model set per kind of runtime. Both are always written, so that separately built
    platforms carry the same shared components."""
    hosted = source is not None and not base
    if source is not None:
        for kind in KINDS:
            for item in proto.catalog_files(catalog, kind):
                if item["release"]:
                    path = proto.local_model(source, item)
                    if hosted:
                        host_file(path, server / item["release"] / item["file"], item["sha256"])
    built = []
    for kind in KINDS:
        table = dict(MODELS)
        for item in proto.catalog_files(catalog, kind):
            url = item["url"]
            if item["release"] and hosted:
                url = f"{item['release']}/{item['file']}"
            elif item["release"] and base:
                url = f"{base}/{item['release']}/{item['file']}"
            entry = (url, item["size"], item["sha256"])
            if table.setdefault(item["file"], entry) != entry:
                raise SystemExit(f"{item['file']} conflicts with a basic model")
        built.append(component(f"models-{kind}", kind, [(d, d["size"]) for d in files(table)], platform="any"))
    return built


def user_download(out: Path, launcher: Path, version: str) -> Path:
    """The only file users download: the launcher and two text files."""
    start = "AutoAMV.exe" if proto.WINDOWS else "autoamv"
    newline = "\r\n" if proto.WINDOWS else "\n"
    note = ("若 Windows 顯示「Windows 已保護您的電腦」，請按「其他資訊」再按「仍要執行」。\n"
            "首次安裝會從 Microsoft 下載 Visual C++ 執行階段元件，授權條款：https://aka.ms/VCRedistLicense\n"
            if proto.WINDOWS else "")
    readme = (f"自動剪歌姬 {version}\n\n請先解壓縮到可寫入的資料夾。\n"
              f"執行 {start}。第一次開啟時可選擇檔案存放位置，之後會自動從網路下載所需元件。\n{note}"
              "日後可在「設定 > 存放位置」變更。\n"
              f"命令列可加上 --storage <資料夾> 指定位置，或加上 --runtime cpu 指定只用 CPU。\n\n"
              "程式會自動檢查更新，在背景下載並於下次啟動時套用。可在「設定 > 更新」調整或回復上一個版本。\n"
              "發生錯誤時會自動把錯誤內容傳給維護者，不含金鑰、素材與檔案路徑，可在「設定 > 錯誤回報」關閉。\n\n"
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


def git(*args: str) -> str:
    try:
        done = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(proto.REPO), *args],
                              capture_output=True, text=True)
    except OSError:
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def release_version(tag: str, main: Path) -> tuple[str, str]:
    """Version and channel from the tag, or from the tag on HEAD. Untagged builds use the source version."""
    if not tag:
        tag = next((t for t in git("tag", "--points-at", "HEAD", "--sort=-v:refname").split() if TAG.fullmatch(t)), "")
    if not tag:
        init = (main / "src" / "auto_amv" / "__init__.py").read_text(encoding="utf-8")
        return re.search(r'__version__ = "(.+?)"', init).group(1), "stable"
    found = TAG.fullmatch(tag)
    if not found or len(found.group(1)) > 40:
        raise SystemExit(f"tag must look like v4.0.0 or v4.0.0-alpha.2: {tag}")
    return found.group(1), found.group(2) or "stable"


def check_launcher(launcher: Path, tag: str, repo: str) -> None:
    """Refuse to publish a launcher that would look for another release or trust another key."""
    body = launcher.read_bytes()
    source = f"https://github.com/{repo}/releases/download/{tag}".encode()
    if source not in body:
        raise SystemExit(f"{launcher} was not built with AUTOAMV_RELEASE={tag}")
    for key in public_keys():
        if key.encode() not in body:
            raise SystemExit(f"{launcher} does not trust every key in release-keys.txt")


def public_keys() -> list[str]:
    lines = (proto.HERE / "release-keys.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def launcher_entry(launcher: Path, server: Path) -> dict:
    """Offer this launcher to installations that run an older one."""
    done = subprocess.run([str(launcher.resolve()), "--version"], capture_output=True, text=True, timeout=30,
                          stdin=subprocess.DEVNULL)
    found = done.stdout.strip()
    if done.returncode or not re.fullmatch(r"\d+\.\d+\.\d+", found):
        raise SystemExit(f"{launcher} did not report its version")
    if version_key(found) < version_key(MIN_LAUNCHER):
        raise SystemExit(f"{launcher} is version {found}; this release needs {MIN_LAUNCHER} or newer")
    name = f"{PLATFORM}-launcher-{found}" + (".exe" if proto.WINDOWS else "")
    shutil.copyfile(launcher, server / name)
    return {"version": found, "file": name, "sha256": proto.sha256(server / name),
            "size": (server / name).stat().st_size}


def data_schema(main: Path) -> int:
    text = (main / "src" / "auto_amv" / "desktop" / "updates.py").read_text(encoding="utf-8")
    return int(re.search(r"(?m)^DATA_SCHEMA = (\d+)", text).group(1))


def release_notes(version: str, given: Path | None) -> str:
    """Plain text shown to users before they update."""
    path = given or NOTES / f"v{version}.txt"
    if given is None and not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8-sig").strip()
    if len(text) > MAX_NOTES:
        raise SystemExit(f"release notes exceed {MAX_NOTES} characters")
    return text


def app_component(app: Path, server: Path, version: str, work: Path, dev: bool = False) -> dict:
    (app / "shell").mkdir()
    for name, body in shell_code(dev).items():
        (app / name).write_bytes(body)
    built = pack(app, work, "app", version, PLATFORM, 512 << 20)
    if len(built["parts"]) == 1:
        with zipfile.ZipFile(work / built["parts"][0]) as packed:
            names = set(packed.namelist())
        missing = [n for n in proto.source_files(app / "main") if f"main/src/{n}" not in names]
        if missing:
            raise SystemExit(f"not packed into the application: {', '.join(missing[:5])}")
    flat = []
    for part in built["parts"]:
        name = f"{PLATFORM}-{Path(part).name}"
        if len(built["parts"]) == 1:
            name = name.removesuffix(".000")
        shutil.move(work / part, server / name)
        flat.append(name)
    return {**built, "parts": flat}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("out", "cache", "frontend", "launcher"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--main", type=Path, default=proto.REPO / "main")
    parser.add_argument("--runtime", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--tag", default="", help="release tag such as v4.0.0; defaults to the tag on HEAD")
    parser.add_argument("--commit", default="", help="source commit, when git is unavailable")
    parser.add_argument("--repo", default=REPO_SLUG, help="GitHub owner/name that hosts the release")
    parser.add_argument("--dev", action="store_true",
                        help="accept a development launcher and keep the window self-test")
    parser.add_argument("--notes", type=Path, help="text shown before updating; defaults to release-notes/<tag>.txt")
    parser.add_argument("--relock", action="store_true", help="resolve Python packages again and rewrite the locks")
    parser.add_argument("--model-source", type=Path,
                        help="with --dev: take release models from <dir>/<release>/<file> and host them in server/")
    parser.add_argument("--model-base-url", default="",
                        help="with --dev: download release models from <url>/<release>/<file>")
    args = parser.parse_args()
    if (args.model_source or args.model_base_url) and not args.dev:
        raise SystemExit("--model-source and --model-base-url are only for local test builds (--dev)")
    base = model_base(args.model_base_url) if args.model_base_url else ""
    if args.model_source and not args.model_source.is_dir():
        raise SystemExit(f"{args.model_source} is not a folder")
    proto.use_certifi()
    version, channel = release_version(args.tag, args.main)
    catalog = proto.read_catalog(args.main, required=not args.dev)
    if not args.dev:
        if not args.tag:
            raise SystemExit("pass --tag for a release, or --dev for a local test build")
        check_launcher(args.launcher, args.tag, args.repo)
    out, cache = args.out.resolve(), args.cache.resolve()
    server = out / "server"
    server.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    sizes = cache / "wheel-sizes.json"
    known = json.loads(sizes.read_text()) if sizes.is_file() else {}
    commit = args.commit or git("rev-parse", "HEAD")

    manifest_path = server / "manifest.json"
    kept, launchers = [], {}
    notes = release_notes(version, args.notes)
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        kept = [c for c in old["components"] if c["platform"] not in (PLATFORM, "any")]
        if kept and (old["version"] != version or old.get("commit", "") != commit):
            raise SystemExit(f"{manifest_path} holds another release; use an empty --out")
        if kept:
            launchers = {k: v for k, v in old.get("launchers", {}).items() if k != PLATFORM}
            notes = notes or old.get("notes", "")

    models = models_components(catalog, server, args.model_source, base)
    if kept and sorted((c["name"], c["id"]) for c in old["components"] if c["platform"] == "any") \
            != sorted((c["name"], c["id"]) for c in models):
        raise SystemExit(f"{manifest_path} holds other models; use the same model options or an empty --out")

    with tempfile.TemporaryDirectory(dir=cache) as temp:
        work = Path(temp)
        proto.extract(proto.fetch(cache, "python"), work)
        python = proto.python_exe(work / "python")
        proto.build_app(args.main, args.frontend, work / "app", work / "python", version)
        (server / "manifest.json.sig").unlink(missing_ok=True)
        shutil.rmtree(server / PLATFORM, ignore_errors=True)
        for stale in server.glob(f"{PLATFORM}-*"):
            stale.unlink()
        launchers[PLATFORM] = launcher_entry(args.launcher, server)
        built = [app_component(work / "app", server, version, work / "packed", args.dev),
                 tools_component(cache), *models]
        try:
            for kind in args.runtime:
                built.append(runtime_component(kind, python, args.main, cache, work, known, args.relock))
        finally:
            sizes.write_text(json.dumps(known))

    manifest = {"version": version, "channel": channel, "commit": commit,
                "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "min_launcher": MIN_LAUNCHER, "data_schema": data_schema(args.main), "notes": notes,
                "launchers": launchers, "components": kept + built}
    problems = models_problems(manifest)
    if problems:
        raise SystemExit("\n".join(problems))
    manifest_path.write_bytes(json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    for c in built:
        own = c["size"] if "parts" in c else sum(d["size"] for d in c["downloads"] if "://" not in d["url"])
        print(f"{c['name']}: {c['size'] >> 20} MiB download, {own / 2**20:.1f} MiB from the release host")
    print("built", user_download(out, args.launcher, version))


if __name__ == "__main__":
    main()
