"""Collect scrubbed error reports and send them to the maintainer's collector in the background.

Nothing is collected unless an endpoint is configured. Reporting must never disturb the application.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import platform
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from auto_amv import __version__
from auto_amv.core.portable import replace_file

logger = logging.getLogger(__name__)

MAX_QUEUED = 50
MAX_PER_HOUR = 20
REPEAT_SECONDS = 3600
MAX_AGE_SECONDS = 7 * 86400
MAX_FRAMES = 40
MAX_MESSAGE = 1500
RETRY_SECONDS = 60.0
MAX_RETRY_SECONDS = 1800.0

# Conditions the user can resolve; they are not defects.
_IGNORED_TYPES = {"ResourceStop", "ResourceInterrupt", "EditConflict", "JobCancelled", "KeyboardInterrupt",
                  "SystemExit", "CancelledError", "GeneratorExit", "ClientDisconnect", "BrokenPipeError",
                  "ConnectionResetError", "ConnectionAbortedError"}
_IGNORED_TEXT = ("not enough disk space", "interpreter shutdown", "cannot schedule new futures")

_PACKAGE = Path(__file__).resolve().parents[1]


def valid_endpoint(url: str, desktop: bool = False) -> bool:
    """HTTPS anywhere; plain HTTP only on this machine or, for servers, inside a Docker network."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        parts.port
    except ValueError:
        return False
    if not host or parts.username or parts.password:
        return False
    if parts.scheme == "https":
        return True
    if parts.scheme != "http":
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return not desktop and "." not in host


# ---- scrubbing ----

_URL = re.compile(r"\b(?:https?|wss?|ftp|file|blob):(?:[^\s'\"<>)\]]|[)\]]+(?=[^\s'\"<>)\],;.:]))+", re.I)
_AUTH = re.compile(r"\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{6,}", re.I)
_SECRET = re.compile(r"((?:api[_-]?key|access[_-]?token|token|secret|password|passwd|authorization|cookie|"
                     r"amv_session)[\"']?\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;&}]+)", re.I)
_KEYLIKE = re.compile(r"\b(?:sk|xai|ghp|gho|github_pat|AIza)[-_A-Za-z0-9]{12,}")
_LONG = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{24,}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IP = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_INPUT = re.compile(r"input_value=.*?(?=, input_type=|$)", re.S)
# An absolute path may hold spaces, so take following words that still contain a separator.
_PATH = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\s\\]|~[\\/]|(?<![\w.:/<>)\]])/(?=[^\s/]+/))"
                   r"[^\s'\"<>|,;]*(?: [^\s'\"<>|,;:]*[\\/][^\s'\"<>|,;]*)*")
_MEDIA = re.compile(r"[^\s'\"<>|/\\:=,;()\[\]]+\.(?:mp4|mkv|mov|avi|webm|flv|wmv|m4v|ts|mp3|wav|flac|m4a|aac|ogg|"
                    r"opus|wma|lrc|srt|vtt|txt|jpg|jpeg|png|webp)\b", re.I)
_QUOTED = re.compile(r"(?<![A-Za-z])'([^'\n]{0,300})'(?![A-Za-z])|\"([^\"\n]{0,300})\"|`([^`\n]{0,300})`|"
                     r"「([^」\n]{0,300})」|『([^』\n]{0,300})』|“([^”\n]{0,300})”")
_IDENT = re.compile(r"^[A-Za-z_$][\w.$]{0,60}(?:\(\))?$")
_SAFE_BEFORE = re.compile(r"(?:attribute|module named|import name|argument|property|properties of \w+ \(reading|"
                          r"reading|setting|variable|of type|filter|encoder|decoder|option|codec|"
                          r"import name '\w{1,60}' from)\s*$", re.I)
_SAFE_AFTER = re.compile(r"^\s*(?:object|codec|is not|has no|codec can't)", re.I)
_KANA = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\uac00-\ud7af\uff66-\uff9f]+")
_FFMPEG = re.compile(r"ffmpeg version|Input #\d|Output #\d|\[(?:\w[\w ]*) @ (?:0x)?[0-9a-f]+\]|Conversion failed")
_FFMPEG_KEEP = re.compile(r"error|invalid|fail|unable|cannot|could not|no such|not found|unknown|unsupported|"
                          r"not supported|denied|no space|impossible|do(es)? not|mismatch|exceed|out of memory|"
                          r"incorrect|not |matches no|non.monoton|too (?:large|small|many)", re.I)


def _condense(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r", "\n").split("\n") if line.strip()]
    if _FFMPEG.search(text):
        # Indented lines carry media tags such as title and artist.
        plain = [line.strip() for line in lines
                 if not line.startswith((" ", "\t")) and not re.match(r"(Input|Output) #|ffmpeg version|built with|"
                                                                      r"configuration:|lib\w+ +\d|frame=|size=", line)]
        picked = [line for line in plain if _FFMPEG_KEEP.search(line)] or plain
        lines = picked[-8:]
    elif len(lines) > 12:
        lines = lines[:4] + ["…"] + lines[-8:]
    return "\n".join(lines)


def _quoted(match: re.Match) -> str:
    inner = next(g for g in match.groups() if g is not None)
    if inner in {"<path>", "<url>", "<file>", "<secret>", ""}:
        return match.group(0)
    if _IDENT.match(inner):
        before = match.string[max(0, match.start() - 40):match.start()]
        after = match.string[match.end():match.end() + 20]
        if _SAFE_BEFORE.search(before) or _SAFE_AFTER.search(after):
            return match.group(0)
    return match.group(0)[0] + "…" + match.group(0)[-1]


def scrub(text: str, secrets: Iterable[str] = (), roots: Iterable[str] = ()) -> str:
    text = str(text or "")[-20000:]
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "<secret>")
    text = _condense(text)
    text = _INPUT.sub("input_value=…", text)
    text = _URL.sub("<url>", text)
    text = _AUTH.sub(r"\1 <secret>", text)
    text = _SECRET.sub(r"\1<secret>", text)
    text = _KEYLIKE.sub("<secret>", text)
    for root in sorted({r for r in roots if r and len(r) > 3}, key=len, reverse=True):
        for form in {root, root.replace("\\", "/"), root.replace("\\", "\\\\")}:
            text = re.sub(re.escape(form) + r"(?:[\\/][^\s'\"<>|,;]*)?", "<path>", text,
                          flags=re.I if os.name == "nt" else 0)
    text = _PATH.sub("<path>", text)
    text = _EMAIL.sub("<email>", text)
    text = _MEDIA.sub("<file>", text)
    text = _LONG.sub("<id>", text)
    text = _IP.sub("<ip>", text)
    text = _QUOTED.sub(_quoted, text)
    text = _KANA.sub("…", text)
    return text.strip()[:MAX_MESSAGE]


# ---- describing errors ----

def _module_path(filename: str) -> str:
    path = filename.replace("\\", "/")
    package = _PACKAGE.as_posix() + "/"
    if path.startswith(package):
        return "auto_amv/" + path[len(package):]
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in path:
            return path.rsplit(marker, 1)[1]
    found = re.search(r"/(?:lib/python3\.\d+|Lib)/(.+)$", path)
    if found:
        return "stdlib/" + found.group(1)
    return path.rsplit("/", 1)[-1]


def _frames(exc: BaseException) -> list[dict]:
    frames = [{"file": _module_path(f.filename), "function": f.name, "line": f.lineno or 0}
              for f in traceback.extract_tb(exc.__traceback__)]
    return frames[-MAX_FRAMES:]


_JS_FRAME = re.compile(r"^\s*(?:at\s+(?:(?P<fn>.*?)\s+\()?)?(?:(?P<ff>[^@\s:/]*)@)?"
                       r"(?P<url>[a-z]+://[^\s()]+?):(?P<line>\d+):(?P<col>\d+)\)?\s*$")


def js_frames(stack: str) -> list[dict]:
    """Parse a browser stack into frames, outermost first like Python."""
    frames = []
    for line in (stack or "").splitlines()[:80]:
        found = _JS_FRAME.match(line)
        if not found:
            continue
        path = urllib.parse.urlsplit(found["url"]).path.lstrip("/")
        if not re.fullmatch(r"[\w./@-]{1,160}", path):
            path = "<script>"
        name = re.sub(r"[^\w.$<>\[\] ]", "", found["fn"] or found["ff"] or "")[:80]
        frames.append({"file": path, "function": name or "?", "line": int(found["line"]), "column": int(found["col"])})
        if len(frames) >= MAX_FRAMES:
            break
    return frames[::-1]


def fingerprint(source: str, kind: str, where: str, message: str, frames: list[dict]) -> str:
    own = [f for f in frames if f["file"].startswith("auto_amv/")] or frames
    if own:
        # Bundled file names and line numbers change between builds.
        key = [f"{re.sub(r'-[A-Za-z0-9_]{8}(?=.js$)', '', f['file'])}:{f['function']}" for f in own[-5:]]
    else:
        key = [re.sub(r"\d+", "0", message)[:200]]
    return hashlib.sha256("\n".join([source, kind, where, *key]).encode()).hexdigest()[:16]


def ignored(exc: BaseException) -> bool:
    if any(cls.__name__ in _IGNORED_TYPES for cls in type(exc).__mro__):
        return True
    from auto_amv.core.machine import stop_reason

    text = str(exc).lower()
    return bool(stop_reason()) or any(needle in text for needle in _IGNORED_TEXT)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    replace_file(temp, path)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def post(url: str, body: bytes, timeout: float = 10) -> int:
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "User-Agent": f"AutoAMV/{__version__}"})
    handlers = [_NoRedirect()]
    try:
        import certifi
        import ssl
        handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=certifi.where())))
    except (ImportError, OSError):
        pass
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        exc.close()
        return exc.code


def retryable(status: int) -> bool:
    # Only a report the collector calls malformed is dropped; 404 may mean it is not deployed yet.
    return not (200 <= status < 300 or status in (400, 413, 422))


class Reporter:
    def __init__(self, folder: Path, endpoint: str, env: str, context: Optional[dict] = None,
                 secrets: Callable[[], Iterable[str]] = lambda: (), roots: Iterable[str] = (),
                 send: Callable[[str, bytes], int] = post):
        self.folder = Path(folder)
        self.queue = self.folder / "queue"
        self.endpoint = endpoint
        self.env = env
        self.context = dict(context or {})
        self.secrets = secrets
        self.roots = [str(r) for r in roots]
        self.send = send
        self.session = uuid.uuid4().hex[:12]
        self._lock = threading.RLock()
        self._seen: dict[str, float] = {}
        self._recent: list[float] = []
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._enabled = _read(self.folder / "config.json").get("enabled", True) is not False

    @property
    def active(self) -> bool:
        return bool(self.endpoint) and self._enabled

    def _pending(self) -> list[Path]:
        try:
            return sorted(self.queue.glob("*.json"))
        except OSError:
            return []

    def status(self) -> dict:
        last = _read(self.folder / "last.json")
        return {"configured": bool(self.endpoint), "enabled": self.active,
                "destination": urllib.parse.urlsplit(self.endpoint).hostname or "",
                "pending": len(self._pending()), "last": last or None}

    def set_enabled(self, enabled: bool) -> dict:
        with self._lock:
            _write(self.folder / "config.json", {"enabled": bool(enabled)})
            self._enabled = bool(enabled)
            if not enabled:
                for path in [*self._pending(), self.folder / "last.json"]:
                    path.unlink(missing_ok=True)
                self._seen.clear()
        return self.status()

    def clean(self, text: str) -> str:
        try:
            secrets = [s for s in self.secrets() if s]
        except Exception:
            secrets = []
        return scrub(text, secrets, self.roots)

    def _context(self) -> dict:
        from auto_amv.core import machine

        total, free = machine.read_memory()
        context = {"os": f"{platform.system()} {platform.release()}", "os_version": platform.version()[:60],
                   "arch": platform.machine(), "python": platform.python_version(),
                   "cpus": os.cpu_count() or 0, "memory_gb": round(total / machine.GIB, 1),
                   "memory_free_gb": round(free / machine.GIB, 1), **self.context}
        guard = machine.active_guard()
        if guard is not None:
            context.update({"gpu": guard.limits.gpu, "workers": guard.limits.workers,
                            "disk_free_gb": round(guard.machine.disk_free / machine.GIB)})
        return context

    def capture(self, source: str, kind: str, message: str, where: str = "", frames: Optional[list] = None,
                level: str = "error", causes: Optional[list] = None) -> Optional[str]:
        if not self.active:
            return None
        frames = frames or []
        kind = re.sub(r"[^\w.]", "", kind)[:80] or "Error"
        message = self.clean(message)
        mark = fingerprint(source, kind, where, message, frames)
        now = time.monotonic()
        with self._lock:
            if mark in self._seen and now - self._seen[mark] < REPEAT_SECONDS:
                return None
            self._recent = [t for t in self._recent if now - t < 3600]
            if len(self._recent) >= MAX_PER_HOUR:
                return None
            self._seen[mark] = now
            self._recent.append(now)
            report = {"schema": 1, "id": uuid.uuid4().hex, "time": _now(), "fingerprint": mark,
                      "source": source, "level": level, "kind": kind, "message": message, "where": where,
                      "frames": frames, "causes": causes or [], "version": __version__, "env": self.env,
                      "session": self.session, "context": self._context()}
            _write(self.queue / f"{time.time_ns():020d}-{report['id'][:8]}.json", report)
            _write(self.folder / "last.json", report)
            for old in self._pending()[:-MAX_QUEUED]:
                old.unlink(missing_ok=True)
        self._wake.set()
        return report["id"]

    def capture_exception(self, exc: BaseException, where: str = "", level: str = "error") -> Optional[str]:
        if not self.active or ignored(exc):
            return None
        causes, seen, cause = [], {id(exc)}, exc
        while len(causes) < 3:
            cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
            if cause is None or id(cause) in seen:
                break
            seen.add(id(cause))
            causes.append({"kind": type(cause).__name__, "message": self.clean(str(cause))[:500],
                           "frames": _frames(cause)[-8:]})
        return self.capture("backend", type(exc).__name__, str(exc), where, _frames(exc), level, causes)

    def flush(self) -> bool:
        """Send what is queued. False means something is left for later."""
        for path in self._pending():
            if not self.active:
                return True
            try:
                if time.time() - path.stat().st_mtime > MAX_AGE_SECONDS:
                    path.unlink(missing_ok=True)
                    continue
                body = path.read_bytes()
            except OSError:
                continue
            try:
                status = self.send(self.endpoint, body)
            except Exception as exc:
                logger.info("error report not sent (%s)", type(exc).__name__)
                return False
            if retryable(status):
                logger.info("error report not accepted (%s)", status)
                return False
            path.unlink(missing_ok=True)
        return True

    def _run(self) -> None:
        delay = RETRY_SECONDS
        while not self._closed.is_set():
            self._wake.clear()
            try:
                done = self.flush()
            except Exception:
                done = False
            if done:
                delay = RETRY_SECONDS
                self._wake.wait()
            else:
                self._closed.wait(delay)
                delay = min(delay * 2, MAX_RETRY_SECONDS)

    def start(self) -> None:
        if self.endpoint and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="amv-error-report", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._closed.set()
        self._wake.set()


# ---- process-wide reporter ----

_current: Optional[Reporter] = None
# Set by the desktop launcher before the application is created.
desktop_options: dict[str, Any] = {}


def current() -> Optional[Reporter]:
    return _current


def install(reporter: Optional[Reporter]) -> None:
    global _current
    if _current is not None and _current is not reporter:
        _current.close()
    _current = reporter
    target = logging.getLogger("auto_amv")
    for handler in list(target.handlers):
        if isinstance(handler, _Handler):
            target.removeHandler(handler)
    if reporter is not None and reporter.endpoint:
        target.addHandler(_Handler())
        if not getattr(threading.excepthook, "_reports", False):
            previous = threading.excepthook

            def hook(args):
                if args.exc_value is not None:
                    report_exception(args.exc_value, "thread")
                previous(args)

            hook._reports = True
            threading.excepthook = hook


def setup(settings) -> Reporter:
    endpoint = (settings.error_report_url or "").strip()
    if endpoint and not valid_endpoint(endpoint, settings.is_desktop):
        logger.warning("AUTO_AMV_ERROR_REPORT_URL is not an acceptable address; error reporting is off")
        endpoint = ""

    def secrets():
        from auto_amv.core.runtime_config import effective_llm

        return [settings.access_token, settings.llm_api_key, effective_llm(settings)["api_key"]]

    options = desktop_options if settings.is_desktop else {}
    roots = [str(p) for p in (settings.root, settings.userdata_dir, settings.models_root) if p]
    reporter = Reporter(options.get("folder") or settings.logs_dir / "error-reports", endpoint, settings.env,
                        context=options.get("context"), secrets=secrets, roots=[*roots, *options.get("roots", [])])
    install(reporter)
    reporter.start()
    return reporter


def retarget(endpoint: str) -> None:
    """Follow an address the launcher received after startup."""
    reporter = _current
    if reporter is None or endpoint == reporter.endpoint or (endpoint and not valid_endpoint(endpoint, True)):
        return
    reporter.endpoint = endpoint
    install(reporter)
    reporter.start()
    reporter._wake.set()


def was_reported(exc: BaseException) -> bool:
    return getattr(exc, "_amv_reported", False)


def report_exception(exc: BaseException, where: str = "", level: str = "error") -> None:
    reporter = _current
    if reporter is None or not reporter.active or was_reported(exc):
        return
    try:
        exc._amv_reported = True
    except Exception:
        pass
    try:
        reporter.capture_exception(exc, where, level)
    except Exception:
        pass


def report_problem(kind: str, message: str, where: str = "", level: str = "error") -> None:
    reporter = _current
    if reporter is None or not reporter.active:
        return
    try:
        reporter.capture("backend", kind, message, where, level=level)
    except Exception:
        pass


class _Handler(logging.Handler):
    """Every logger.error/logger.exception in the application becomes a report.

    A warning opts in with extra={"report": True} inside an except block.
    """

    def __init__(self):
        super().__init__(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == __name__:
            return
        recovered = bool(getattr(record, "report", False))
        if record.levelno < logging.ERROR and not recovered:
            return
        level = "error" if record.levelno >= logging.ERROR else "warning"
        # The template only: arguments may hold user content.
        where = str(record.msg)[:120]
        exc = record.exc_info[1] if record.exc_info else (sys.exc_info()[1] if recovered else None)
        if exc is not None:
            report_exception(exc, where, level)
        else:
            report_problem("LoggedError", where, record.name, level)
