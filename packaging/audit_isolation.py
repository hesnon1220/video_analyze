"""Check that a built package only depends on its own files and the operating system.

Run with the bundled Python:
<python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV dir> <audio file>
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

WINDOWS = sys.platform == "win32"
# Redistributable runtimes that exist on many developer machines but not on a clean Windows.
REDIST = ("msvcp", "msvcr", "vcruntime", "vcomp", "concrt", "vccorlib", "mfc", "cublas", "cudart", "cudnn",
          "cufft", "curand", "cusparse", "cusolver", "nvrtc", "nvjitlink", "libiomp", "zlib", "libssl", "libcrypto",
          "cupti", "nvblas", "nvperf", "nvtools", "nvtx", "torch", "c10", "fbgemm", "asmjit", "uv.dll", "shm.dll")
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


CACHE_VARS = ("TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
              "TORCH_EXTENSIONS_DIR")
HOSTILE_VARS = (*CACHE_VARS, "TORCHINDUCTOR_FX_GRAPH_CACHE", "PYTORCH_KERNEL_CACHE_PATH", "TRITON_HOME",
                "TRITON_DUMP_DIR", "CUDA_HOME", "CUDA_PATH_V13_2", "NVTOOLSEXT_PATH", "PYTORCH_CUDA_ALLOC_CONF", "HF_HUB_CACHE")
# ONNX Runtime keeps its telemetry device id and event queue here.
TELEMETRY = Path("cache", "xdg", "Microsoft", "DeveloperTools", ".onnxruntime")
# Names PyTorch, Triton and the CUDA stack give their caches.
CACHE_NAMES = ("torch", "triton", "computecache", "cuda", "cupti", "cutlass", "nvrtc", "flashinfer", "tilelang",
               "huggingface")


def host_caches(host: dict, temp: str) -> list[Path]:
    """Places outside the package where those caches would land."""
    home = Path(host.get("USERPROFILE") or host.get("HOME") or Path.home())
    roots = [home, home / ".cache", Path(temp)]
    if WINDOWS:
        roaming = Path(host.get("APPDATA") or home / "AppData" / "Roaming")
        local = Path(host.get("LOCALAPPDATA") or home / "AppData" / "Local")
        roots += [roaming, local, local / "Temp", roaming / "NVIDIA", local / "NVIDIA"]
    else:
        roots += [Path("/tmp"), Path("/var/tmp"), Path(host.get("XDG_CACHE_HOME") or home / ".cache")]
    found = set()
    for root in roots:
        try:
            found.update(p for p in root.iterdir()
                         if p.name == ".nv" or any(n in p.name.lower() for n in CACHE_NAMES))
        except OSError:
            pass
    return sorted(found)


def cache_state(host: dict, temp: str) -> dict:
    state = {}
    for folder in host_caches(host, temp):
        try:
            state[str(folder)] = folder.stat().st_mtime_ns
            seen = 0
            for root, _, names in os.walk(folder):
                for name in names:
                    path = os.path.join(root, name)
                    state[path] = os.lstat(path).st_mtime_ns
                seen += len(names) + 1
                if seen > 20000:
                    break
        except OSError:
            pass
    return state


def tree_state(root: Path) -> set:
    return {os.path.join(folder, name) for folder, _, names in os.walk(root) for name in names}


def load_torch_beside_host_cuda(problems: list[str]):
    """Import PyTorch next to a pretend CUDA toolkit and report any DLL folder taken from it."""
    import importlib.util
    import re
    from auto_amv.pipeline import torch_runtime

    if not WINDOWS:
        return torch_runtime.load_torch()
    source = (Path(importlib.util.find_spec("torch").origin).parent / "version.py").read_text("utf-8")
    version = re.search(r"^cuda\b.*=\s*['\"]([0-9.]+)", source, re.M)
    with tempfile.TemporaryDirectory() as host:
        (Path(host) / "NVIDIA Corporation" / "NvToolsExt" / "bin" / "x64").mkdir(parents=True)
        if version:
            (Path(host) / "NVIDIA GPU Computing Toolkit" / "CUDA" / f"v{version.group(1)}" / "bin").mkdir(parents=True)
        saved, add = os.environ.get("ProgramFiles"), os.add_dll_directory

        def watched(path):
            if inside(path, Path(host)):
                problems.append(f"PyTorch searches host folder {Path(path).relative_to(host)}")
            return add(path)

        os.environ["ProgramFiles"], os.add_dll_directory = host, watched
        try:
            return torch_runtime.load_torch()
        finally:
            os.add_dll_directory = add
            os.environ.pop("ProgramFiles")
            if saved is not None:
                os.environ["ProgramFiles"] = saved


def exercise_torch(gpu: bool, problems: list[str]) -> None:
    """Load the libraries PyTorch pulls in lazily, and every network definition."""
    import importlib
    import pkgutil
    from auto_amv.pipeline import models, torch_runtime

    torch = load_torch_beside_host_cuda(problems)
    for info in pkgutil.iter_modules(models.__path__):
        importlib.import_module(f"{models.__name__}.{info.name}")
    import safetensors.torch  # noqa: F401
    device = "cuda" if gpu else "cpu"
    if gpu:
        torch_runtime.selftest()
    with torch.inference_mode():
        x = torch.ones(2, 4, 32, 16, device=device)
        torch.nn.functional.scaled_dot_product_attention(x, x, x).cpu()
        torch.fft.rfft(x).abs().cpu()
        torch.linalg.inv(torch.eye(8, device=device)).cpu()
        torch.rand(8, device=device).cpu()


def main() -> int:
    home, audio = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    app = home / "components" / "app" / json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))["app"]
    sys.path.insert(0, str(app / "main" / "src"))
    from auto_amv.desktop import launcher

    layout = launcher.load_layout(home)
    problems = static_audit(layout)
    launcher.prepare_folders(layout)
    real, real_temp = dict(os.environ), tempfile.gettempdir()
    caches_before = cache_state(real, real_temp)
    shipped_before = tree_state(layout.runtime) | tree_state(layout.app)
    hostile = ("OMP_NUM_THREADS", "OPENCV_FFMPEG_CAPTURE_OPTIONS", "REQUESTS_CA_BUNDLE", "CUDA_PATH",
               "CT2_FORCE_CPU_ISA", *HOSTILE_VARS)
    host = {**os.environ, **dict.fromkeys(hostile, "x"), "OMP_NUM_THREADS": "99", "SSL_CERT_FILE": "x",
            "HOME": "x"}
    launcher.enter_environment(layout, host)
    telemetry = layout.userdata / TELEMETRY
    shutil.rmtree(telemetry, ignore_errors=True)
    for key in hostile:
        if os.environ.get(key) == host[key]:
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
    if inference.torch_available():
        exercise_torch(gpu, problems)
        print(f"torch: exercised on {'cuda' if gpu else 'cpu'} (CUDA {inference.cuda_major()} libraries)")
        if not layout.runtime.name.startswith("cuda"):
            problems.append("the CPU runtime contains PyTorch")
        for key in CACHE_VARS:
            if not inside(os.environ.get(key, "/"), home):
                problems.append(f"{key} points outside the package: {os.environ.get(key)}")
    elif layout.runtime.name.startswith("cuda"):
        problems.append("PyTorch is missing from the GPU runtime")
    detector = detection.PersonDetector(layout.models / inference.DETECTOR_MODEL.filename, gpu)
    detector.detect(np.zeros((360, 640, 3), np.uint8))
    with tempfile.TemporaryDirectory() as temp:
        if stems.isolate_vocals(audio, Path(temp), True, enable_gpu=gpu) is None:
            problems.append("separation failed")
    recognizer = asr.Recognizer({}, {"enable_gpu": gpu}, lambda: None, print)
    recognizer.transcribe(samples, "ja")

    if telemetry.exists():
        problems.append(f"ONNX Runtime telemetry is active: {telemetry.relative_to(home)}")
    caches_after = cache_state(real, real_temp)
    leaked = sorted(p for p, stamp in caches_after.items() if caches_before.get(p) != stamp and not inside(p, home))
    problems += [f"cache written outside the package: {p}" for p in leaked[:10]]
    added = sorted((tree_state(layout.runtime) | tree_state(layout.app)) - shipped_before)
    problems += [f"file written into the components: {p}" for p in added[:10]]
    kept = [p for p in (layout.userdata / "cache").rglob("*") if p.is_dir() and any(p.iterdir())
            and any(n in p.name.lower() for n in CACHE_NAMES)]
    print(f"caches: watched {len(caches_before)} outside entries, kept inside:",
          ", ".join(str(p.relative_to(home)) for p in kept) or "none written")

    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        # PyTorch gives generated modules such as torch.ops a bare file name.
        if isinstance(file, str) and not os.path.isabs(file) and getattr(module, "__name__", "").startswith("torch."):
            continue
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
