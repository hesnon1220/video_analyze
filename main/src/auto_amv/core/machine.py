"""Measure the host and derive safe working limits. Inactive outside the desktop application."""
from __future__ import annotations

import ctypes
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)
IS_WINDOWS = sys.platform == "win32"
GIB = 1024 ** 3

AUTO_WORKERS = 4
MAX_WORKERS = 6
MAX_TOOL_THREADS = 8
START_MEMORY = 1.5 * GIB
# Measured peak of vocal separation is about 2.7 to 3.2 GiB including the process itself.
SEPARATION_MEMORY = 3.0 * GIB
WATCH_SECONDS = 3.0
LOW_MEMORY_SAMPLES = 5

# Approximate working memory in GiB: (CPU int8, GPU float16, CPU float32).
SPEECH_MODELS = {
    "tiny": (0.4, 1.0, 0.6), "base": (0.6, 1.0, 1.0), "small": (1.2, 2.0, 2.2), "medium": (2.5, 5.0, 5.0),
    "large-v3-turbo": (2.5, 6.0, 5.5), "turbo": (2.5, 6.0, 5.5), "distil-large-v3": (2.5, 6.0, 5.5),
    "large-v1": (4.0, 10.0, 9.0), "large-v2": (4.0, 10.0, 9.0), "large-v3": (4.0, 10.0, 9.0),
}
SPEECH_FALLBACK = ("medium", "small", "base")
# Approximate peak working memory of analysis models in GiB: (ONNX Runtime, PyTorch).
# The text models are left out because they cost less than the rules that would replace them.
ANALYSIS_MODELS = {
    "transnet": (0.5, 0.8), "beat_this": (1.5, 0.8), "semantic": (1.0, 1.0), "semantic_text": (2.2, 2.0),
}
# Paid once, the first time PyTorch is imported.
TORCH_MEMORY = 0.6 * GIB


class ResourceStop(RuntimeError):
    """A job was refused or stopped to protect the host. The message is shown to the user."""


class ResourceInterrupt(BaseException):
    """Unwinds a running job past the pipeline's fallback handlers."""


@dataclass
class Machine:
    cpus: int
    cores: int
    memory_total: int
    memory_free: int
    disk_total: int
    disk_free: int
    disk_kind: str = "unknown"
    on_battery: bool = False
    gpu_allowed: bool = True
    gpu_total: int = 0


@dataclass
class Limits:
    workers: int
    max_workers: int
    tool_threads: int
    memory_reserve: int
    disk_reserve: int
    gpu: bool
    separation: bool
    speech_models: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def memory_reserve(total: int) -> int:
    return int(_clamp(total * 0.15, 1.5 * GIB, 4 * GIB))


def disk_reserve(total: int) -> int:
    return int(_clamp(total * 0.03, 3 * GIB, 8 * GIB))


def critical_memory(total: int) -> int:
    return int(_clamp(total * 0.04, 0.5 * GIB, 1 * GIB))


def plan_limits(m: Machine) -> Limits:
    reasons: list[str] = []
    cpus = max(1, m.cpus)
    cores = max(1, min(m.cores or cpus, cpus))
    known = m.memory_total > 0
    reserve = memory_reserve(m.memory_total)
    budget = max(0, m.memory_free - reserve) if known else 0

    workers = min(AUTO_WORKERS, cpus // 2, cores - 1 if cores > 2 else cores)
    ceiling = min(MAX_WORKERS, max(workers, cpus // 2))
    tools = min(MAX_TOOL_THREADS, cpus // 2)

    by_memory = max(1, int(budget / GIB - 0.5)) if known else 1
    if by_memory < workers:
        reasons.append("可用記憶體較少")
    workers, ceiling = min(workers, by_memory), min(ceiling, by_memory)
    tools = min(tools, max(1, int(budget / (0.5 * GIB))))
    if m.disk_kind == "hdd" and workers > 3:
        workers = 3
        reasons.append("資料位於傳統硬碟")
    if m.on_battery:
        workers, tools = min(workers, 2), max(1, tools // 2)
        reasons.append("使用電池供電")

    gpu = m.gpu_allowed
    models = [name for name, (cpu, *_) in SPEECH_MODELS.items() if name in ("tiny", "base") or cpu * GIB <= min(budget, m.memory_total / 4)]
    return Limits(
        workers=max(1, workers), max_workers=max(1, ceiling), tool_threads=max(1, tools),
        memory_reserve=reserve, disk_reserve=disk_reserve(m.disk_total), gpu=gpu,
        separation=known and m.memory_free >= SEPARATION_MEMORY, speech_models=models, reasons=reasons,
    )


def estimate_disk(duration: float, render: dict[str, Any], input_bytes: int = 0, analyze_only: bool = False) -> int:
    """Bytes a job may need. Intermediates are intra-only frames kept in several copies."""
    duration = max(0.0, float(duration or 0))
    need = 1.0 * GIB + input_bytes * 0.1 + duration * 44100 * 4 * 4
    if not analyze_only:
        pixels = int(render.get("width") or 1280) * int(render.get("height") or 720)
        try:
            fps = _clamp(float(render.get("fps")), 1, 120)
        except (TypeError, ValueError):
            fps = 30.0
        bits = 2.0 if int(render.get("crf", 18) or 0) == 0 else 1.2
        need += duration * pixels * fps * bits / 8 * 6
    return int(need)


# ---- live readings ----

class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "commit_total", "commit_free", "v1", "v2", "v3")]


def _read(path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def _cgroup() -> Path:
    for line in _read("/proc/self/cgroup").splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return Path("/sys/fs/cgroup")


def read_memory() -> tuple[int, int]:
    """Total and available bytes, or zeros when unknown."""
    if IS_WINDOWS:
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0, 0
        # Allocations fail once the commit limit is reached, even with free RAM.
        return int(status.total), int(min(status.free, status.commit_free))
    info = {}
    for line in _read("/proc/meminfo").splitlines():
        key, _, value = line.partition(":")
        if value.split():
            info[key] = int(value.split()[0]) * 1024
    total, free = info.get("MemTotal", 0), info.get("MemAvailable", info.get("MemFree", 0))
    group = _cgroup()
    limit = _read(group / "memory.max")
    if limit.isdigit() and int(limit) < total:
        used = int(_read(group / "memory.current") or 0)
        for line in _read(group / "memory.stat").splitlines():
            if line.startswith("inactive_file "):
                used = max(0, used - int(line.split()[1]))
        total, free = int(limit), min(free, max(0, int(limit) - used))
    return total, free


def read_cpus() -> int:
    count = os.cpu_count() or 1
    if IS_WINDOWS:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        mine, every = ctypes.c_size_t(), ctypes.c_size_t()
        if k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(every)):
            count = bin(mine.value).count("1") or count
        return count
    if hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    quota = _read(_cgroup() / "cpu.max").split()
    if len(quota) == 2 and quota[0].isdigit():
        count = min(count, math.ceil(int(quota[0]) / int(quota[1])))
    return max(1, count)


def read_cores() -> int:
    if IS_WINDOWS:
        k32 = ctypes.WinDLL("kernel32")
        size = ctypes.c_ulong(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not size.value or not k32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
            return 0
        count = at = 0
        while at + 8 <= size.value:
            step = int.from_bytes(buffer.raw[at + 4:at + 8], "little")
            if not step:
                break
            count, at = count + 1, at + step
        return count
    cores = set()
    for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        core = _read(cpu / "topology" / "core_id")
        if core:
            cores.add((_read(cpu / "topology" / "physical_package_id"), core))
    return len(cores)


def read_battery() -> bool:
    if IS_WINDOWS:
        status = (ctypes.c_ubyte * 12)()
        return bool(ctypes.windll.kernel32.GetSystemPowerStatus(status)) and status[0] == 0
    return any(_read(s / "type") == "Battery" and _read(s / "scope") != "Device"
               and _read(s / "status") == "Discharging" for s in Path("/sys/class/power_supply").glob("*"))


def read_disk(path: Path) -> tuple[int, int]:
    path = Path(path)
    while not path.exists() and path.parent != path:
        path = path.parent
    usage = shutil.disk_usage(path)
    return usage.total, usage.free


# ---- active guard ----

class Guard:
    def __init__(self, data: Path, disk_kind: str = "unknown", gpu_allowed: bool = True, gpu_total: int = 0,
                 max_workers: int = 0, fixed_disk: Optional[float] = None):
        self.data = Path(data)
        self.disk_kind = disk_kind
        self.gpu_allowed = gpu_allowed
        self.gpu_total = gpu_total
        self.cap = max(0, int(max_workers or 0))
        self.fixed_disk = fixed_disk
        self.cpus, self.cores = read_cpus(), read_cores()
        self._lock = threading.Lock()
        self._active = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.reason = ""
        self.refresh()

    def refresh(self) -> Limits:
        total, free = read_memory()
        disk_total, disk_free = read_disk(self.data)
        self.machine = Machine(self.cpus, self.cores, total, free, disk_total, disk_free,
                               self.disk_kind, read_battery(), self.gpu_allowed, self.gpu_total)
        limits = plan_limits(self.machine)
        if self.cap:
            limits.workers = min(limits.workers, self.cap)
            limits.max_workers = min(limits.max_workers, self.cap)
            limits.tool_threads = min(limits.tool_threads, self.cap)
        if self.fixed_disk is not None:
            limits.disk_reserve = min(limits.disk_reserve, int(max(0.0, self.fixed_disk) * GIB))
        self.limits = limits
        return limits

    def workers(self, requested: int) -> int:
        return min(requested, self.limits.max_workers) if requested > 0 else self.limits.workers

    def check_start(self, needed: int) -> None:
        limits = self.refresh()
        m = self.machine
        if m.memory_total and m.memory_free < START_MEMORY:
            raise ResourceStop(f"可用記憶體只剩 {m.memory_free / GIB:.1f} GB，請先關閉其他程式再重試。")
        required = needed + limits.disk_reserve if self.fixed_disk is None else int(self.fixed_disk * GIB)
        if m.disk_free < required:
            raise ResourceStop(f"這次工作約需 {required / GIB:.1f} GB 磁碟空間（含保留空間），目前只剩 "
                               f"{m.disk_free / GIB:.1f} GB。請清出空間或降低輸出解析度。")

    def danger(self) -> tuple[str, bool]:
        """Return why work must stop and whether it is urgent."""
        _, free = read_disk(self.data)
        if self.limits.disk_reserve and free < self.limits.disk_reserve // 2:
            return "磁碟空間即將用完，已停止工作以保護電腦。請清出空間後重試。", True
        total, memory = read_memory()
        if total and memory < critical_memory(total):
            return "可用記憶體即將耗盡，已停止工作以保護電腦。請關閉其他程式後重試。", False
        return "", False

    def _watch(self, stop: threading.Event) -> None:
        low = 0
        with keep_awake(), full_speed():
            while not stop.wait(WATCH_SECONDS):
                try:
                    reason, urgent = self.danger()
                except OSError:
                    continue
                low = low + 1 if reason else 0
                if reason and (urgent or low >= LOW_MEMORY_SAMPLES):
                    logger.warning("stopping work: %s", reason)
                    self.reason = reason
                    return

    @contextmanager
    def working(self) -> Iterator[None]:
        with self._lock:
            if not self._active:
                self.reason = ""
                self._stop = threading.Event()
                self._thread = threading.Thread(target=self._watch, args=(self._stop,),
                                                name="amv-guard", daemon=True)
                self._thread.start()
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1
                if not self._active:
                    self._stop.set()
                    self._thread.join(2)
                    self.reason = ""

    def busy(self) -> bool:
        with self._lock:
            return self._active > 0

    def report(self) -> dict[str, Any]:
        self.refresh()
        return {"machine": asdict(self.machine), "limits": asdict(self.limits)}


_guard: Optional[Guard] = None


def install_guard(guard: Optional[Guard]) -> None:
    global _guard
    _guard = guard


def active_guard() -> Optional[Guard]:
    return _guard


def stop_reason() -> str:
    return _guard.reason if _guard is not None else ""


def can_separate() -> bool:
    if _guard is None:
        return True
    total, free = read_memory()
    return bool(total) and free >= SEPARATION_MEMORY


def can_load_model(name: str, backend: str) -> bool:
    """Whether an analysis model fits without pushing the host into the critical range."""
    if _guard is None or name not in ANALYSIS_MODELS:
        return True
    total, free = read_memory()
    if not total:
        return True
    onnx, torch = ANALYSIS_MODELS[name]
    need = (torch if backend == "torch" else onnx) * GIB + critical_memory(total)
    if backend == "torch" and "torch" not in sys.modules:
        need += TORCH_MEMORY
    return free >= need


def can_prefetch(size: float) -> bool:
    """Background decoding is optional and only runs with memory to spare."""
    if _guard is None:
        return True
    total, free = read_memory()
    return not total or (_guard.limits.max_workers > 1 and free - memory_reserve(total) >= size + GIB)


def fit_speech_model(name: str, device: str, gpu_free: Optional[int] = None) -> str:
    """Return the requested model or the largest smaller one that fits now."""
    if _guard is None or name in ("tiny", "base"):
        return name
    total, free = read_memory()
    budget = min(free - memory_reserve(total) // 2, total / 4)

    def fits(model: str) -> bool:
        cpu, vram, full = SPEECH_MODELS[model]
        if device == "cpu-float32":
            cpu = full
        # Keep enough RAM either way, because a failed GPU run is retried on the CPU.
        return cpu * GIB <= budget and (device != "cuda" or gpu_free is None or vram * GIB <= gpu_free)

    if fits(name):
        return name
    smaller = [m for m in SPEECH_FALLBACK if SPEECH_MODELS[m][0] < SPEECH_MODELS[name][0]]
    return next((m for m in smaller if fits(m)), "base")


# ---- protection against jobs that repeatedly take the machine down ----

MAX_CRASHES = 2


def _crash_file() -> Optional[Path]:
    return _guard.data / "running-job.json" if _guard is not None else None


def _crash_state() -> dict:
    import json

    try:
        data = json.loads(_read(_crash_file()) or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _save_crash_state(state: dict) -> None:
    import json

    try:
        _crash_file().write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass


def count_crash() -> None:
    """At startup, a marker left behind means the last run ended abruptly."""
    if _guard is None:
        return
    state = _crash_state()
    if state.get("running"):
        _save_crash_state({"job": state.get("job"), "crashes": int(state.get("crashes") or 0) + 1})


def crashed_repeatedly(job: str) -> bool:
    if _guard is None:
        return False
    state = _crash_state()
    if state.get("job") == job and int(state.get("crashes") or 0) >= MAX_CRASHES:
        _save_crash_state({})
        return True
    return False


def mark_running(job: str) -> None:
    state = _crash_state()
    crashes = int(state.get("crashes") or 0) if state.get("job") == job else 0
    _save_crash_state({"job": job, "crashes": crashes, "running": True})


def mark_stopped() -> None:
    if _guard is not None and _crash_file().exists():
        _save_crash_state({})


def lower_priority() -> None:
    """Let the user's other programs stay responsive. Child tools inherit this."""
    try:
        if IS_WINDOWS:
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
        elif os.nice(0) < 5:
            os.nice(5 - os.nice(0))
    except OSError:
        pass


def _power_throttling(managed: bool) -> bool:
    """Ask Windows not to slow this process down, or hand the decision back to the system."""
    if not IS_WINDOWS:
        return False
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
        # PROCESS_POWER_THROTTLING_STATE: version, EXECUTION_SPEED control, state off.
        state = (ctypes.c_uint * 3)(1, 0 if managed else 1, 0)
        return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, state, ctypes.sizeof(state)))
    except (OSError, AttributeError):
        return False


@contextmanager
def full_speed() -> Iterator[None]:
    """Keep Windows from throttling a low-priority background process while it works on mains power.

    Throttling made CPU inference about 2.5 times slower. The lower priority still yields to other programs.
    """
    lifted = IS_WINDOWS and not read_battery() and _power_throttling(False)
    try:
        yield
    finally:
        if lifted:
            _power_throttling(True)


@contextmanager
def keep_awake() -> Iterator[None]:
    """Prevent automatic sleep while work runs. Must enter and leave on the same thread."""
    if IS_WINDOWS:
        state = ctypes.windll.kernel32.SetThreadExecutionState
        state.argtypes = [ctypes.c_uint]
        state(0x80000001)
        try:
            yield
        finally:
            state(0x80000000)
        return
    holder = None
    tool = "/usr/bin/systemd-inhibit"
    if os.path.exists(tool) and os.path.exists("/run/systemd/system"):
        try:
            # cat ends when our end of the pipe closes, even if this process dies.
            holder = subprocess.Popen(
                [tool, "--what=sleep:idle", "--who=AutoAMV", "--why=Editing video", "--mode=block", "/bin/cat"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            holder = None
    try:
        yield
    finally:
        if holder is not None:
            holder.stdin.close()
            try:
                holder.wait(2)
            except subprocess.TimeoutExpired:
                holder.kill()
