"""Check that a built package only depends on its own files and the operating system.

Run with the bundled Python:
<python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV dir> <audio file>
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

WINDOWS = sys.platform == "win32"
# Redistributable runtimes that exist on many developer machines but not on a clean Windows.
REDIST = ("msvcp", "msvcr", "vcruntime", "vcomp", "concrt", "vccorlib", "mfc", "cublas", "cudart", "cudnn",
          "cufft", "curand", "cusparse", "cusolver", "nvrtc", "nvjitlink", "libiomp", "zlib", "libssl", "libcrypto")
DRIVER = ("nvcuda", "nvml", "nvapi", "nvwgf", "nvd3d", "nvoglv", "nvgpucomp", "nvldumd", "nvobjectloader",
          "nvmemmapstorage", "nvppe", "nvptxjitcompiler", "nvcubins", "nvdiag", "nvdxgdmal", "nvpresent",
          "nvspcap", "nvcamera", "nvfatbinaryloader", "nvvm", "libcuda", "libnvidia")


OS_RUNTIME = {"msvcrt.dll", "msvcp_win.dll"}
OPTIONAL = {"tbb12.dll"}  # numba falls back to another threading layer


def is_redist(name: str) -> bool:
    return name.startswith(REDIST) and name not in OS_RUNTIME


def pe_imports(path: Path) -> set[str]:
    data = path.read_bytes()
    try:
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return set()
        sections, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
        opt = pe + 24
        dirs = opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20B else 96)
        table = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(sections)]

        def offset(rva):
            for vsize, va, rsize, raw in table:
                if va <= rva < va + max(vsize, rsize):
                    return rva - va + raw
            raise ValueError(rva)

        found = set()
        for index, size, field in ((1, 20, 12), (13, 32, 4)):
            rva = struct.unpack_from("<I", data, dirs + 8 * index)[0]
            if not rva:
                continue
            at = offset(rva)
            while any(data[at:at + size]):
                name = offset(struct.unpack_from("<I", data, at + field)[0])
                found.add(data[name:data.index(b"\0", name)].decode("ascii").lower())
                at += size
        return found
    except (struct.error, ValueError, IndexError):
        return set()


def static_audit(layout) -> list[str]:
    problems = []
    if not WINDOWS:
        return problems
    system = Path(os.environ["SYSTEMROOT"]) / "System32"
    for root, shared in ((layout.runtime, layout.runtime), (layout.ffmpeg_dir, layout.ffmpeg_dir),
                         (layout.shell.parent, layout.shell.parent)):
        files = [p for p in root.rglob("*") if p.suffix.lower() in {".dll", ".pyd", ".exe"}]
        bundled = {p.name.lower() for p in files}
        for p in files:
            for dep in pe_imports(p):
                if dep in bundled or dep in OPTIONAL or dep.startswith(("api-ms-", "ext-ms-")):
                    continue
                if is_redist(dep) or not (system / dep).exists():
                    problems.append(f"{p.relative_to(layout.home)} needs {dep}")
        print(f"static: {len(files)} binaries in {root.relative_to(layout.home)}")
    return problems


def loaded_modules() -> list[str]:
    if not WINDOWS:
        return sorted({line.split(None, 5)[5].strip() for line in open("/proc/self/maps")
                       if len(line.split(None, 5)) == 6 and ".so" in line})
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    k.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    handles, needed = (wintypes.HMODULE * 2048)(), wintypes.DWORD()
    k.K32EnumProcessModules(k.GetCurrentProcess(), handles, ctypes.sizeof(handles), ctypes.byref(needed))
    names = []
    for h in handles[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        buf = ctypes.create_unicode_buffer(1024)
        k.GetModuleFileNameW(h, buf, 1024)
        names.append(buf.value)
    return names


def inside(path: str, root: Path) -> bool:
    return os.path.normcase(os.path.abspath(path)).startswith(os.path.normcase(str(root)) + os.sep)


def main() -> int:
    home, audio = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    app = home / "components" / "app" / json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))["app"]
    sys.path.insert(0, str(app / "main" / "src"))
    from auto_amv.desktop import launcher

    layout = launcher.load_layout(home)
    problems = static_audit(layout)
    launcher.prepare_folders(layout)
    host = {**os.environ, "OMP_NUM_THREADS": "99", "OPENCV_FFMPEG_CAPTURE_OPTIONS": "x", "SSL_CERT_FILE": "x",
            "REQUESTS_CA_BUNDLE": "x", "CUDA_PATH": "x", "CT2_FORCE_CPU_ISA": "x", "HOME": "x"}
    launcher.enter_environment(layout, host)
    for key in ("OMP_NUM_THREADS", "OPENCV_FFMPEG_CAPTURE_OPTIONS", "REQUESTS_CA_BUNDLE", "CUDA_PATH",
                "CT2_FORCE_CPU_ISA"):
        if key in os.environ:
            problems.append(f"inherited {key}")
    problems += [f"sys.path entry {p}" for p in sys.path if p and not inside(p, home)]

    import librosa, sklearn.cluster, sudachipy, uvicorn, fastapi, cv2  # noqa: F401
    import numpy as np
    from auto_amv.pipeline import auto_lyrics_annotation as notes, auto_lyrics_audio as asr, detection, inference, stems

    samples = asr.load_audio(audio)
    librosa.beat.beat_track(y=samples, sr=16000)
    notes.japanese_reading("期待した未来")
    gpu = inference.cuda_available()
    print("gpu:", gpu)
    detector = detection.PersonDetector(layout.models / inference.DETECTOR_MODEL.filename, gpu)
    detector.detect(np.zeros((360, 640, 3), np.uint8))
    with tempfile.TemporaryDirectory() as temp:
        if stems.isolate_vocals(audio, Path(temp), True, enable_gpu=gpu) is None:
            problems.append("separation failed")
    recognizer = asr.Recognizer({}, {"enable_gpu": gpu}, lambda: None, print)
    recognizer.transcribe(samples, "ja")

    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and not inside(file, home) and Path(file).resolve() != Path(__file__).resolve():
            problems.append(f"python module {file}")

    system = os.environ.get("SYSTEMROOT", "")
    outside = []
    for lib in loaded_modules():
        if inside(lib, home):
            continue
        name = Path(lib).name.lower()
        outside.append(lib)
        if name.startswith(DRIVER):
            continue
        if WINDOWS and is_redist(name):
            problems.append(f"external library {lib}")
        elif WINDOWS and not inside(lib, Path(system)):
            # Nothing in the package imports these; security software injects them.
            print("   injected by other software:", lib)
    print(f"loaded {len(loaded_modules())} libraries, {len(outside)} from the OS or GPU driver")
    for lib in outside:
        if not WINDOWS or "driverstore" in lib.lower() or Path(lib).name.lower().startswith(DRIVER):
            print("  ", lib)
    if not WINDOWS:
        out = subprocess.run(["ldd", str(layout.ffmpeg_dir / "ffmpeg")], capture_output=True, text=True).stdout
        print(out)
        problems += [line for line in out.splitlines() if "not found" in line]
    for item in sorted(set(problems)):
        print("PROBLEM", item)
    print("AUDIT FAILED" if problems else "AUDIT OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
