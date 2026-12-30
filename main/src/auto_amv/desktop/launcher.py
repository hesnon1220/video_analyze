"""Start the portable application: prepare isolated folders, serve, and open the window."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional
from xml.sax.saxutils import escape

IS_WINDOWS = sys.platform == "win32"
DEFAULT_PORT = 18090
DATA_FOLDERS = ("output", "logs", "cache", "webview", "backups", "tmp")
# Only these host variables reach the backend: basic OS facts and network proxies.
_KEEP = {
    "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "OS", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "PROCESSOR_LEVEL", "PROCESSOR_REVISION",
    "PROGRAMDATA", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
}


@dataclass
class Layout:
    home: Path
    app: Path
    runtime: Path
    tools: Path
    userdata: Path
    models: Path

    @property
    def ffmpeg_dir(self) -> Path:
        return self.tools / "ffmpeg" / "bin"

    @property
    def fonts_dir(self) -> Path:
        return self.tools / "fonts"

    @property
    def shell(self) -> Path:
        return self.tools / "shell" / ("electron.exe" if IS_WINDOWS else "electron")

    def shell_command(self) -> list[str]:
        """Releases keep the window code with the application; older packages keep it beside Electron."""
        code = self.app / "shell"
        return [str(self.shell), str(code)] if (code / "package.json").is_file() else [str(self.shell)]


def _read_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return data if isinstance(data, dict) else {}


def load_layout(home: Path) -> Layout:
    home = Path(home).resolve()
    current = _read_state(home / "state" / "current.json")
    locations = _read_state(home / "state" / "locations.json")
    storage = (home / locations["storage"]).resolve() if locations.get("storage") else home

    def component(kind: str) -> Path:
        name = str(current.get(kind) or "")
        if not name or name in {".", ".."} or any(c in name for c in "/\\:"):
            raise RuntimeError(f"state/current.json 缺少有效的 {kind} 元件")
        path = storage / "components" / kind / name
        if not path.is_dir():
            raise RuntimeError(f"找不到元件：{path}")
        return path

    def location(kind: str) -> Path:
        value = locations.get(kind)
        return (home / value).resolve() if value else storage / kind

    return Layout(home, component("app"), component("runtime"), component("tools"),
                  location("userdata"), location("models"))


def prepare_folders(layout: Layout) -> None:
    for name in DATA_FOLDERS:
        (layout.userdata / name).mkdir(parents=True, exist_ok=True)
    layout.models.mkdir(parents=True, exist_ok=True)
    for leftover in (layout.userdata / "tmp").iterdir():
        if leftover.is_dir() and not leftover.is_symlink():
            shutil.rmtree(leftover, ignore_errors=True)
        else:
            try:
                leftover.unlink()
            except OSError:
                pass


def backend_environment(layout: Layout, host: Mapping[str, str]) -> dict[str, str]:
    env = {k: v for k, v in host.items() if k.upper() in _KEEP}
    cache, tmp = layout.userdata / "cache", str(layout.userdata / "tmp")
    home = cache / "home"
    folders = {
        "XDG_CACHE_HOME": cache / "xdg", "XDG_CONFIG_HOME": cache / "config",
        "XDG_DATA_HOME": cache / "data", "XDG_STATE_HOME": cache / "state",
        "HF_HOME": cache / "huggingface", "NUMBA_CACHE_DIR": cache / "numba",
        "CUDA_CACHE_PATH": cache / "cuda", "MPLCONFIGDIR": cache / "matplotlib",
        "TORCH_HOME": cache / "torch",
    }
    if IS_WINDOWS:
        system = Path(host.get("SYSTEMROOT") or host.get("SystemRoot") or r"C:\Windows")
        search = [layout.ffmpeg_dir, layout.runtime, system / "System32", system]
        folders.update({"USERPROFILE": home, "APPDATA": home / "AppData" / "Roaming",
                        "LOCALAPPDATA": home / "AppData" / "Local"})
        folders["HOME"] = home
    else:
        search = [layout.ffmpeg_dir, Path("/usr/bin"), Path("/bin")]
        folders["HOME"] = home
    for key, folder in folders.items():
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    fontconfig = cache / "fonts.conf"
    fontconfig.write_text(
        '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>'
        f"<dir>{escape(layout.fonts_dir.as_posix())}</dir>"
        f"<cachedir>{escape((cache / 'fontconfig').as_posix())}</cachedir></fontconfig>\n",
        encoding="utf-8")
    env.update({
        "PATH": os.pathsep.join(map(str, search)),
        "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp,
        "FONTCONFIG_FILE": str(fontconfig),
        "HF_HUB_DISABLE_TELEMETRY": "1", "ORT_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
        "AUTO_AMV_TOOLS_DIR": str(layout.ffmpeg_dir),
        "AUTO_AMV_FONTS_DIR": str(layout.fonts_dir),
        "AUTO_AMV_MODELS_ROOT": str(layout.models),
    })
    try:
        source = _read_state(layout.home / "state" / "models.json").get("base_url")
    except (OSError, ValueError):
        source = None
    if isinstance(source, str) and source:
        env["AUTO_AMV_MODEL_BASE_URL"] = source
    return env


def shell_environment(layout: Layout, host: Mapping[str, str], url: str, token: str) -> dict[str, str]:
    """The window keeps the real home so save dialogs and external links behave normally."""
    env = {k: v for k, v in host.items() if not k.upper().startswith(("AUTO_AMV_", "ELECTRON_", "NODE_"))}
    data = layout.userdata / "webview"
    tmp = str(layout.userdata / "tmp")
    env.update({"TEMP": tmp, "TMP": tmp, "TMPDIR": tmp,
                "AUTOAMV_URL": url, "AUTOAMV_TOKEN": token, "AUTOAMV_DATA": str(data)})
    if IS_WINDOWS:
        system = Path(host.get("SYSTEMROOT") or host.get("SystemRoot") or r"C:\Windows")
        env["PATH"] = os.pathsep.join(map(str, (layout.shell.parent, system / "System32", system)))
    else:
        env["GSETTINGS_BACKEND"] = "memory"
        for key, name in (("XDG_CONFIG_HOME", "config"), ("XDG_CACHE_HOME", "cache"),
                          ("XDG_DATA_HOME", "data"), ("XDG_STATE_HOME", "state")):
            (data / "xdg" / name).mkdir(parents=True, exist_ok=True)
            env[key] = str(data / "xdg" / name)
            env[f"AUTOAMV_HOST_{key}"] = host.get(key, "")
    return env


def bind_socket(preferred: int) -> socket.socket:
    for port in (preferred, 0):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if IS_WINDOWS:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError:
            sock.close()
    raise RuntimeError("找不到可用的本機連接埠")


def acquire_lock(path: Path):
    handle = path.open("a+")
    try:
        if IS_WINDOWS:
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def build_settings(layout: Layout, port: int, token: str, min_free_gb: Optional[float] = None,
                   cpu_threads: int = 0):
    from auto_amv.core.settings import FixedSettings

    extra = {} if min_free_gb is None else {"min_free_gb": min_free_gb}
    return FixedSettings(
        root=layout.app, env="desktop", host="127.0.0.1", port=port,
        userdata_dir=layout.userdata, models_root=layout.models, frontend_dir=layout.app / "frontend",
        config_path=layout.app / "main" / "configs" / "default.yaml",
        cors_origins=f"http://127.0.0.1:{port}", allowed_hosts="127.0.0.1",
        access_token=token, cookie_secure=False, enable_docs=False,
        rate_limit_per_minute=1200, enable_yolo=True, enable_demucs=True,
        cpu_threads=cpu_threads, **extra,
    )


def enter_environment(layout: Layout, host: Mapping[str, str]) -> None:
    """Replace the inherited process environment with the isolated one."""
    import mimetypes
    import tempfile

    env = backend_environment(layout, host)
    os.environ.clear()
    os.environ.update(env)
    _use_bundled_certificates()
    tempfile.tempdir = str(layout.userdata / "tmp")
    # Use Python's built-in table only, ignoring the registry and /etc/mime.types.
    mimetypes.knownfiles = []
    mimetypes._mimetypes_read_windows_registry = None
    mimetypes._winreg = None
    mimetypes.init()
    if IS_WINDOWS:
        import ctypes
        # Resolve DLLs from the program folder, System32 and explicitly added folders only.
        ctypes.WinDLL("kernel32").SetDefaultDllDirectories(0x1000)


def _use_bundled_certificates() -> None:
    import importlib.util

    spec = importlib.util.find_spec("certifi")
    if spec and spec.origin and not IS_WINDOWS:
        bundle = Path(spec.origin).parent / "cacert.pem"
        if bundle.is_file():
            os.environ["SSL_CERT_FILE"] = str(bundle)


def report_options(layout: Layout, host: Mapping[str, str], detected: Optional[dict]) -> dict:
    """Shared with the native launcher, which reports failures that happen outside the backend."""
    hardware = (detected or {}).get("hardware") or {}
    system = hardware.get("os") or {}
    context = {"runtime": layout.runtime.name, "launcher": str((detected or {}).get("launcher") or "")}
    if system.get("name"):
        context["os"] = str(system["name"])[:80]
    if system.get("display"):
        context["display"] = str(system["display"])[:20]
    gpus = [g for g in hardware.get("gpus") or [] if isinstance(g, dict)]
    if gpus:
        context["gpu_model"] = ", ".join(f"{g.get('name', '')} {g.get('driver', '')}".strip() for g in gpus)[:160]
    roots = [str(layout.home), str(layout.runtime.parents[2]), host.get("USERPROFILE", ""), host.get("HOME", "")]
    return {"folder": layout.home / "state" / "error-reports", "context": context, "roots": roots}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="autoamv")
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--headless", action="store_true", help="serve without opening a window")
    parser.add_argument("--min-free-gb", type=float, default=None)
    parser.add_argument("--cpu-threads", type=int, default=0, help="limit worker threads (0 = automatic)")
    parser.add_argument("--selftest", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--supervised", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--launcher", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--folder-picker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report-url", default="", help=argparse.SUPPRESS)
    parser.add_argument("--updates", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--trial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    extra = [f"--selftest={args.selftest.resolve()}"] if args.selftest else []

    layout = load_layout(args.home)
    lock = acquire_lock(layout.home / "state" / "instance.lock")
    if lock is None:
        print("自動剪歌姬已經在執行中。", file=sys.stderr)
        return 1
    prepare_folders(layout)
    _bind_children()
    host = dict(os.environ)
    enter_environment(layout, host)
    os.chdir(layout.userdata)

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    window = None
    committed = threading.Event()
    report_lock = threading.Lock()
    report = {"url": args.report_url, "live": False}

    def follow_reports(url: Optional[str] = None) -> None:
        """The launcher may learn a new report address before or after startup."""
        with report_lock:
            if url is None:
                report["live"] = True
            else:
                report["url"] = url
            if report["live"]:
                from auto_amv.core import error_report

                error_report.retarget(report["url"])

    def listen(lifeline) -> None:
        """The launcher holds this pipe open; its end means the launcher is gone."""
        for line in lifeline:
            line = line.strip()
            if line == "commit":
                committed.set()
            elif line.split(" ")[0] == "report" and args.updates:
                follow_reports(line[7:].strip())
            elif line == "focus" and window is not None and window.poll() is None:
                try:
                    window.stdin.write(b"focus\n")
                    window.stdin.flush()
                except OSError:
                    pass
        stop.set()

    if args.supervised:
        threading.Thread(target=listen, args=(_take_stdin(),), name="amv-lifeline", daemon=True).start()

    from auto_amv.core import machine
    from auto_amv.desktop import preflight

    machine.lower_priority()
    try:
        detected = _read_state(layout.home / "state" / "hardware.json") if args.supervised else None
    except ValueError:
        detected = None
    try:
        guard = preflight.prepare(layout, args.cpu_threads, args.min_free_gb, detected)
    except RuntimeError as exc:
        print(exc, file=sys.stderr, flush=True)
        return 1
    limits = guard.limits
    print(f"運算設定：分析 {limits.workers} 緒（上限 {limits.max_workers}），轉檔 {limits.tool_threads} 緒，"
          f"GPU {'可用' if limits.gpu else '停用'}，保留磁碟 {limits.disk_reserve / machine.GIB:.0f} GB",
          file=sys.stderr, flush=True)
    for problem in preflight.report()["problems"]:
        print(problem, file=sys.stderr, flush=True)
    if stop.is_set():
        return 0

    sock = bind_socket(args.port)
    port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    token = secrets.token_urlsafe(32)

    import uvicorn

    from auto_amv.core.settings import install_settings
    from auto_amv.desktop import web

    settings = build_settings(layout, port, token, args.min_free_gb, 0)
    if args.supervised and (args.report_url or args.updates):
        from auto_amv.core import error_report

        settings.error_report_url = args.report_url
        error_report.desktop_options = report_options(layout, host, detected)
    install_settings(settings)
    from auto_amv.desktop import storage

    restart = threading.Event()

    def request_restart() -> None:
        restart.set()
        stop.set()

    storage.current = storage.Storage(layout, args.launcher if args.supervised else None, host, request_restart,
                                      picker=args.folder_picker, headless=args.headless)
    from auto_amv.desktop import updates

    updates.current = updates.Updates(layout.home, args.supervised and args.updates, request_restart, args.headless)
    ticket = web.issue_ticket() if args.headless else ""
    from auto_amv.api.app import app

    if args.supervised and args.updates:
        follow_reports()

    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, proxy_headers=False,
                                           timeout_graceful_shutdown=3, lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            return 1
        time.sleep(0.05)

    if args.supervised and args.trial:
        # Nobody uses this release until the launcher has confirmed the switch.
        try:
            updates.self_check(url, token)
        except Exception as exc:
            print(f"UpdateCheckError: {type(exc).__name__} {exc}", file=sys.stderr, flush=True)
            os._exit(1)
        print(f"{updates.CONTROL}ready {url}", flush=True)
        while not committed.wait(0.1):
            if stop.is_set():
                os._exit(0)

    code = 0
    if args.headless:
        print(f"{url}/desktop/enter?token={ticket}", flush=True)
    else:
        # Outside the backend's group, so browsers it opens outlive the application.
        detach = {"creationflags": 0x01000000} if IS_WINDOWS else {"start_new_session": True}
        window = subprocess.Popen([*layout.shell_command(), *extra], env=shell_environment(layout, host, url, token),
                                  cwd=str(layout.userdata), stdin=subprocess.PIPE, **detach)
    while not stop.wait(0.3):
        if not thread.is_alive():
            code = 1
            break
        if window is not None and window.poll() is not None:
            code = 1 if window.returncode else 0
            if code and not IS_WINDOWS:
                print("視窗無法啟動。若系統限制非特權使用者命名空間，Chromium 沙箱將無法使用。"
                      "可改用 --headless 啟動，再以瀏覽器開啟顯示的網址。", file=sys.stderr, flush=True)
            break
    if window is not None and window.poll() is None:
        window.terminate()
        if restart.is_set():
            try:
                window.wait(10)
            except subprocess.TimeoutExpired:
                window.kill()
    server.should_exit = True
    thread.join(5)
    # Unfinished jobs stay marked as running and resume on the next start.
    if code == 0:
        machine.mark_stopped()
        if restart.is_set():
            code = storage.RESTART_CODE
    if not IS_WINDOWS and args.supervised and os.getpgrp() == os.getpid():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(os.getpid(), signal.SIGTERM)
        time.sleep(0.2)
        _kill_group_members()
    os._exit(code)


def _take_stdin():
    """Move the pipe off fd 0; on Windows a pending read there blocks libraries that inspect stdin."""
    private = os.dup(0)
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    if IS_WINDOWS:
        import ctypes
        import msvcrt

        setter = ctypes.WinDLL("kernel32").SetStdHandle
        setter.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
        setter(-10 & 0xFFFFFFFF, msvcrt.get_osfhandle(0))
    return os.fdopen(private, "r", encoding="utf-8", errors="replace")


def _kill_group_members() -> None:
    me = os.getpid()
    for entry in Path("/proc").glob("[0-9]*"):
        pid = int(entry.name)
        try:
            if pid != me and os.getpgid(pid) == me:
                os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _bind_children() -> None:
    """Make tool processes end with the backend on Windows."""
    if not IS_WINDOWS:
        return
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("limits", ctypes.c_size_t * 4)]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x2000 | 0x0800  # kill on close, allow breakaway for the window
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
