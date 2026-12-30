"""Assemble the portable prototype for the platform this script runs on.

python packaging/build_prototype.py --out <dir> --cache <dir> --fonts <dir> --models <dir> --frontend <dist>
Rerunning keeps the runtime and tools and refreshes the application.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WINDOWS = sys.platform == "win32"
PY_TAG, PY_VER, ELECTRON = "20261215", "3.11.18", "45.8.3"
PY_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PY_TAG}/"
# BtbN keeps the last build of each month for two years.
FF_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/"
FF_NAME = "ffmpeg-n8.1.3-1018-g945159fc5b-"
EL_URL = f"https://github.com/electron/electron/releases/download/v{ELECTRON}/"
SOURCES = {
    True: {
        "python": (PY_URL + f"cpython-{PY_VER}+{PY_TAG}-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
                   "6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e"),
        "ffmpeg": (FF_URL + FF_NAME + "win64-gpl-shared-8.1.zip",
                   "c857d67074b27ebbe31f22aaffea840dbf471d199c141b7fa89f1f18c28c4022"),
        "electron": (EL_URL + f"electron-v{ELECTRON}-win32-x64.zip",
                     "ecd177071a451c969516cc945187ea1c9dcd5c95804c852081e8d36a994c7600"),
    },
    False: {
        "python": (PY_URL + f"cpython-{PY_VER}+{PY_TAG}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
                   "5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3"),
        "ffmpeg": (FF_URL + FF_NAME + "linux64-gpl-shared-8.1.tar.xz",
                   "e74164b65c9ea1487ace76af2c1ff7b3b1476bd4d62bd584b0fd986e0a8f3222"),
        "electron": (EL_URL + f"electron-v{ELECTRON}-linux-x64.zip",
                     "274b637d90afc70e027efac2423161769b4ccc953c3af248d0287af6e6fe5d4c"),
    },
}[WINDOWS]
OUTFIT = ("https://raw.githubusercontent.com/google/fonts/c6f965a0afa8fa6ceb9909884fc9a6c035b5a29f/"
          "ofl/outfit/Outfit%5Bwght%5D.ttf", "Outfit.ttf")
FONTS = [f"Noto{kind}CJK-{weight}.ttc" for kind in ("Sans", "Serif") for weight in ("Regular", "Bold")]
MODELS = {
    "yolox_nano.onnx": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    "UVR-MDX-NET-Voc_FT.onnx": "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
}
VC_RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
              "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll")
# Microsoft Visual C++ Redistributable 14.52.37025. The installer is never run; DLLs are unpacked from it.
VC_REDIST = ("https://download.visualstudio.microsoft.com/download/pr/c5d455ba-0384-409f-a5c4-c8faba4b0205/"
             "7ACA0477C32519E54D888102ECF02495C8C05F83D61858A73BF75958DDC29835/VC_redist.x64.exe",
             "7aca0477c32519e54d888102ecf02495c8c05f83d61858a73bf75958ddc29835")
if WINDOWS:
    SOURCES["vcredist"] = VC_REDIST
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".cache")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def use_certifi() -> None:
    """Some Windows certificate stores hold expired intermediates that break urllib."""
    try:
        import certifi
    except ImportError:
        return
    import ssl
    context = ssl.create_default_context(cafile=certifi.where())
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)))


def download(url: str, target: Path) -> None:
    print("download", url, flush=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    os.replace(partial, target)


def fetch(cache: Path, kind: str) -> Path:
    url, expected = SOURCES[kind]
    target = cache / url.rsplit("/", 1)[1]
    if not target.is_file():
        download(url, target)
    if expected and sha256(target) != expected:
        raise SystemExit(f"checksum mismatch: {target}")
    return target


def extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if archive.suffix != ".zip":
        with tarfile.open(archive) as tar:
            tar.extractall(target)
        return
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            path = Path(zipped.extract(info, target))
            mode = info.external_attr >> 16
            if not WINDOWS and stat.S_IMODE(mode) and path.is_file():
                path.chmod(stat.S_IMODE(mode))


def python_exe(runtime: Path) -> Path:
    return runtime / ("python.exe" if WINDOWS else "bin/python3")


def write(path: Path, text: str, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))


def requirements(main: Path, gpu: bool) -> list[str]:
    wanted = ["certifi"]
    for name in ("requirements.txt", "requirements-subtitles.txt",
                 "requirements-gpu.txt" if gpu else "requirements-optional.txt"):
        lines = (line.split("#")[0].strip() for line in (main / name).read_text(encoding="utf-8").splitlines())
        wanted += [line for line in lines if line and not line.startswith("pytest")]
    return wanted


def vc_runtime(cache: Path) -> dict[str, bytes]:
    """Unpack the DLLs from Microsoft's installer the same way the launcher does."""
    data = fetch(cache, "vcredist").read_bytes()
    expand = str(Path(os.environ["SYSTEMROOT"]) / "System32" / "expand.exe")
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        work = Path(temp)

        def unpack(cab: str, pattern: str, into: str) -> Path:
            (work / into).mkdir()
            subprocess.run([expand, f"-F:{pattern}", cab, into], cwd=work, capture_output=True)
            return work / into

        at, count = 0, 0
        while (at := data.find(b"MSCF\0\0\0\0", at)) >= 0 and len(data) - at >= 36:
            size = struct.unpack_from("<I", data, at + 8)[0]
            if size < 36 or size > len(data) - at or data[at + 24:at + 26] != b"\x03\x01":
                at += 8
                continue
            (work / f"o{count}.cab").write_bytes(data[at:at + size])
            at += size
            for inner in sorted(unpack(f"o{count}.cab", "*", f"o{count}").iterdir()):
                with inner.open("rb") as handle:
                    if handle.read(8) != b"MSCF\0\0\0\0":
                        continue
                found = unpack(f"o{count}\\{inner.name}", "*.dll_amd64", f"i{count}-{inner.name}")
                if (found / f"{VC_RUNTIME[0]}_amd64").is_file():
                    return {name: (found / f"{name}_amd64").read_bytes() for name in VC_RUNTIME}
            count += 1
    raise SystemExit("Visual C++ runtime not found in the redistributable")


def build_runtime(cache: Path, main: Path, runtime: Path, gpu: bool) -> None:
    done = runtime / ".complete"
    if done.exists() and done.read_bytes() == b"ok":
        return
    shutil.rmtree(runtime, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=runtime.parent) as temp:
        extract(fetch(cache, "python"), Path(temp))
        os.replace(Path(temp) / "python", runtime)
    if WINDOWS:
        for name, body in vc_runtime(cache).items():
            (runtime / name).write_bytes(body)

    wanted = requirements(main, gpu)
    whisper = [item for item in wanted if item.startswith("faster-whisper")]
    pip = [str(python_exe(runtime)), "-I", "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
    subprocess.run([*pip, "install", "-q", "--no-warn-script-location", "--only-binary", ":all:",
                    *[item for item in wanted if item not in whisper]], check=True)
    subprocess.run([*pip, "install", "-q", "--no-deps", *whisper], check=True)
    frozen = subprocess.run([*pip, "freeze"], check=True, capture_output=True, text=True).stdout
    write(runtime / "installed.txt", frozen)
    # TensorRT is never used and would look for libraries on the host.
    for unused in runtime.rglob("*onnxruntime_providers_tensorrt*"):
        unused.unlink()
    # Console scripts embed the build path and are not used.
    if WINDOWS:
        shutil.rmtree(runtime / "Scripts", ignore_errors=True)
    done.write_text("ok")


def build_tools(cache: Path, fonts: Path, tools: Path) -> None:
    done = tools / ".complete"
    if not (done.exists() and done.read_bytes() == b"ok"):
        shutil.rmtree(tools, ignore_errors=True)
        tools.mkdir(parents=True)
        with tempfile.TemporaryDirectory(dir=tools) as temp:
            extract(fetch(cache, "ffmpeg"), Path(temp))
            source = next(Path(temp).iterdir())
            target = tools / "ffmpeg"
            shutil.copytree(source / "bin", target / "bin", symlinks=True, ignore=shutil.ignore_patterns("ffplay*"))
            if not WINDOWS:
                shutil.copytree(source / "lib", target / "lib", symlinks=True,
                                ignore=shutil.ignore_patterns("pkgconfig"))
            shutil.copyfile(source / "LICENSE.txt", target / "LICENSE.txt")
        extract(fetch(cache, "electron"), tools / "shell")
        (tools / "shell" / "resources" / "default_app.asar").unlink(missing_ok=True)
        (tools / "fonts").mkdir()
        for name in FONTS:
            shutil.copyfile(fonts / name, tools / "fonts" / name)
        outfit = cache / OUTFIT[1]
        if not outfit.is_file():
            download(OUTFIT[0], outfit)
        shutil.copyfile(outfit, tools / "fonts" / OUTFIT[1])
        done.write_text("ok")
    shutil.copytree(HERE / "shell", tools / "shell" / "resources" / "app", dirs_exist_ok=True)


def write_sources(notices: Path) -> None:
    write(notices / "SOURCES.txt",
          f"FFmpeg (GPL): {SOURCES['ffmpeg'][0]}\nSource and build scripts: https://github.com/BtbN/FFmpeg-Builds\n"
          "The FFmpeg license is in components/tools/*/ffmpeg/LICENSE.txt.\n"
          f"Python: {SOURCES['python'][0]}\nElectron: {SOURCES['electron'][0]}\n"
          "Electron and Chromium licenses are in components/tools/*/shell/.\n"
          "Python package licenses are in each *.dist-info folder under components/runtime/.\n"
          + (f"Microsoft Visual C++ Redistributable: {VC_REDIST[0]}\n"
             "License terms: https://aka.ms/VCRedistLicense\n" if WINDOWS else ""))


def stamp_version(app: Path, version: str) -> None:
    """Write the release version into the packaged copy, leaving the source tree alone."""
    for name, pattern, new in (("src/auto_amv/__init__.py", r'(?m)^__version__ = ".+?"', f'__version__ = "{version}"'),
                               ("configs/default.yaml", r"(?m)^  version: .*$", f'  version: "{version}"')):
        path = app / "main" / name
        text, count = re.subn(pattern, new, path.read_text(encoding="utf-8"), count=1)
        if not count:
            raise SystemExit(f"no version found in {name}")
        write(path, text)


def build_app(main: Path, frontend: Path, app: Path, runtime: Path, version: str = "") -> None:
    shutil.rmtree(app, ignore_errors=True)
    shutil.copytree(main / "src", app / "main" / "src", ignore=SKIP)
    shutil.copytree(main / "configs", app / "main" / "configs")
    if version:
        stamp_version(app, version)
    shutil.copytree(frontend, app / "frontend")
    shutil.copytree(HERE / "licenses", app / "THIRD_PARTY_NOTICES")
    write_sources(app / "THIRD_PARTY_NOTICES")
    if (REPO / "LICENSE").is_file():
        shutil.copyfile(REPO / "LICENSE", app / "LICENSE.txt")
    index = app / "frontend" / "index.html"
    html = re.sub(r'\s*<link[^>]*fonts\.(?:googleapis|gstatic)\.com[^>]*>', "", index.read_text(encoding="utf-8"))
    write(index, html.replace("</head>", '  <link rel="stylesheet" href="/desktop-fonts/fonts.css" />\n  </head>'))
    write(app / "boot.py",
          "import sys\nfrom pathlib import Path\n\n"
          "here = Path(__file__).resolve().parent\n"
          "sys.path.insert(0, str(here / 'main' / 'src'))\n"
          "from auto_amv.desktop.launcher import main\n\n"
          "sys.exit(main(['--home', str(here.parents[2]), *sys.argv[1:]]))\n")
    subprocess.run([str(python_exe(runtime)), "-I", "-m", "compileall", "-q",
                    "--invalidation-mode", "unchecked-hash", "-s", str(app), str(app / "main" / "src")], check=True)


def build_models(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in MODELS.items():
        if (target / name).is_file():
            continue
        found = next((p for p in source.rglob(name)), None)
        if found is None or sha256(found) != expected:
            raise SystemExit(f"model missing or invalid: {name}")
        shutil.copyfile(found, target / name)
    whisper = target / "auto_lyrics" / "faster-whisper-base"
    if not whisper.exists():
        found = next((p for p in source.rglob("faster-whisper-base") if (p / "model.bin").is_file()), None)
        if found is None:
            raise SystemExit("model missing: faster-whisper-base")
        shutil.copytree(found, whisper, ignore=SKIP)


def write_launcher(out: Path, ids: dict, native: Path | None = None) -> None:
    runtime, app = f"components/runtime/{ids['runtime']}", f"components/app/{ids['app']}/boot.py"
    flags = "-I -B -X utf8"
    if native is not None:
        start = "AutoAMV.exe" if WINDOWS else "autoamv"
        shutil.copyfile(native, out / start)
        (out / start).chmod(0o755)
        (out / "AutoAMV.cmd").unlink(missing_ok=True)
    elif WINDOWS:
        command = f'"%~dp0{runtime}/python.exe" {flags} "%~dp0{app}" %*'.replace("/", "\\")
        write(out / "AutoAMV.cmd", f"@echo off\nsetlocal\n{command}\nif errorlevel 1 pause\n", "\r\n")
        start = "AutoAMV.cmd"
    else:
        start = "autoamv"
        write(out / start, f'#!/bin/sh\nhere="$(dirname "$(readlink -f "$0")")"\n'
                           f'exec "$here/{runtime}/bin/python3" {flags} "$here/{app}" "$@"\n')
        (out / start).chmod(0o755)
    write(out / "README.txt",
          f"自動剪歌姬 桌面原型 {ids['app']}\n\n執行 {start} 開啟程式，關閉視窗即結束。\n"
          "專案與設定都存在 userdata 資料夾。整個資料夾可以搬到其他位置。\n"
          "刪除整個資料夾即可移除。\n", "\r\n" if WINDOWS else "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("out", "cache", "fonts", "models", "frontend"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--main", type=Path, default=REPO / "main")
    parser.add_argument("--launcher", type=Path, default=None, help="native launcher from build_launcher.sh")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    use_certifi()
    out, cache = args.out.resolve(), args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    init = (args.main / "src" / "auto_amv" / "__init__.py").read_text(encoding="utf-8")
    ids = {"app": re.search(r'__version__ = "(.+?)"', init).group(1),
           "runtime": ("cuda" if args.gpu else "cpu") + "-proto", "tools": "proto"}
    parts = {kind: out / "components" / kind / name for kind, name in ids.items()}
    for part in parts.values():
        part.parent.mkdir(parents=True, exist_ok=True)

    build_runtime(cache, args.main, parts["runtime"], args.gpu)
    build_tools(cache, args.fonts, parts["tools"])
    build_app(args.main, args.frontend, parts["app"], parts["runtime"])
    build_models(args.models, out / "models")
    write(out / "state" / "current.json", json.dumps(ids, indent=2) + "\n")
    write_launcher(out, ids, args.launcher)
    if (REPO / "LICENSE").is_file():
        shutil.copyfile(REPO / "LICENSE", out / "LICENSE.txt")
    notices = out / "THIRD_PARTY_NOTICES"
    shutil.copytree(HERE / "licenses", notices, dirs_exist_ok=True)
    shutil.copyfile(parts["tools"] / "ffmpeg" / "LICENSE.txt", notices / "FFmpeg-LICENSE.txt")
    write_sources(notices)
    if args.archive:
        kind = "zip" if WINDOWS else "gztar"
        print(shutil.make_archive(str(out), kind, out.parent, out.name))
    print("built", out)


if __name__ == "__main__":
    main()
