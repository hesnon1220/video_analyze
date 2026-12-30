import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_amv.core import machine, portable
from auto_amv.core.cancellation import check_cancelled, guard_scope
from auto_amv.core.machine import GIB, Machine, plan_limits
from auto_amv.core.resources import plan_resources
from auto_amv.core.settings import FixedSettings, install_settings
from auto_amv.desktop import launcher, preflight, web
from auto_amv.pipeline import inference

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def host(cpus=16, cores=8, total=32, free=20, **extra):
    return Machine(cpus, cores, int(total * GIB), int(free * GIB), 1000 * GIB, 300 * GIB, **extra)


@pytest.mark.parametrize("battery, expected", [(False, [False, True]), (True, [])])
def test_throttling_is_lifted_only_on_mains_power(monkeypatch, battery, expected):
    calls = []
    monkeypatch.setattr(machine, "IS_WINDOWS", True)
    monkeypatch.setattr(machine, "read_battery", lambda: battery)
    monkeypatch.setattr(machine, "_power_throttling", lambda managed: calls.append(managed) or True)
    with machine.full_speed():
        assert calls == expected[:1]
    assert calls == expected


def test_throttling_call_is_accepted():
    assert machine._power_throttling(False) == machine.IS_WINDOWS
    assert machine._power_throttling(True) == machine.IS_WINDOWS


def test_limits_follow_the_machine():
    strong = plan_limits(host())
    assert (strong.workers, strong.max_workers, strong.tool_threads) == (4, 6, 8)
    assert strong.separation and "large-v3" in strong.speech_models

    small = plan_limits(host(4, 2, 8, 4))
    assert small.workers == 2 and small.max_workers == 2 and small.tool_threads == 2
    assert "small" in small.speech_models and "large-v3" not in small.speech_models

    tight = plan_limits(host(16, 8, 8, 2.5))
    assert tight.workers == 1 and tight.max_workers == 1 and not tight.separation
    assert tight.speech_models == ["tiny", "base"]

    assert plan_limits(host(disk_kind="hdd")).workers == 3
    battery = plan_limits(host(on_battery=True))
    assert battery.workers == 2 and battery.tool_threads == 4
    unknown = plan_limits(host(total=0, free=0))
    assert unknown.workers == 1 and unknown.tool_threads == 1
    assert plan_limits(host(1, 1)).workers == 1


def test_live_readings(tmp_path):
    total, free = machine.read_memory()
    assert 0 < free <= total
    assert machine.read_cpus() >= 1 and machine.read_cores() >= 1
    assert machine.read_disk(tmp_path / "missing")[0] > 0
    assert isinstance(machine.read_battery(), bool)


def test_disk_estimate():
    hd = {"width": 1280, "height": 720, "fps": "source", "crf": 18}
    base = machine.estimate_disk(240, hd)
    assert 4 * GIB < base < 15 * GIB
    assert machine.estimate_disk(240, {**hd, "width": 3840, "height": 2160}) > 5 * base
    assert machine.estimate_disk(240, hd, analyze_only=True) < base / 2


@pytest.fixture
def guard(tmp_path, monkeypatch):
    state = {"memory": (16 * GIB, 8 * GIB), "disk": (500 * GIB, 200 * GIB)}
    monkeypatch.setattr(machine, "read_memory", lambda: state["memory"])
    monkeypatch.setattr(machine, "read_disk", lambda _: state["disk"])
    monkeypatch.setattr(machine, "read_cpus", lambda: 8)
    monkeypatch.setattr(machine, "read_cores", lambda: 8)
    monkeypatch.setattr(machine, "read_battery", lambda: False)
    monkeypatch.setattr(machine, "WATCH_SECONDS", 0.02)
    active = machine.Guard(tmp_path)
    active.state = state
    machine.install_guard(active)
    yield active
    machine.install_guard(None)


def test_manual_threads_are_capped(guard):
    assert plan_resources(cpu_threads=64, sample=False)["worker_threads"] == 4
    guard.state["memory"] = (16 * GIB, 4 * GIB)
    assert plan_resources(cpu_threads=64, sample=False)["worker_threads"] == 1
    limited = portable.limit_threads(["ffmpeg", "-y", "-i", "a", "-i", "b", "out.mp4"])
    assert limited.count("-threads") == 3 and limited[-1] == "out.mp4"
    assert portable.limit_threads(["ffmpeg", "-version"]) == ["ffmpeg", "-version"]


def test_start_checks_and_models(guard):
    guard.check_start(10 * GIB)
    with pytest.raises(machine.ResourceStop, match="磁碟"):
        guard.check_start(198 * GIB)
    assert machine.fit_speech_model("large-v3", "cpu") == "large-v3"
    assert machine.fit_speech_model("large-v3", "cuda", 3 * GIB) == "small"
    guard.state["memory"] = (16 * GIB, 3 * GIB)
    assert machine.fit_speech_model("large-v3", "cpu") == "small"
    guard.state["memory"] = (16 * GIB, GIB)
    assert not machine.can_separate()
    with pytest.raises(machine.ResourceStop, match="記憶體"):
        guard.check_start(0)


def _wait_for_stop(guard):
    deadline = time.time() + 5
    while not guard.reason and time.time() < deadline:
        time.sleep(0.02)
    assert guard.reason


def test_watchdog_interrupts_only_guarded_work(guard):
    from auto_amv.pipeline.probe import run_command

    with guard.working(), guard_scope():
        guard.state["disk"] = (500 * GIB, GIB)
        _wait_for_stop(guard)
        with pytest.raises(machine.ResourceInterrupt):
            run_command([sys.executable, "-c", "import time; time.sleep(30)"], 60)
    assert not guard.reason
    guard.reason = "x"
    check_cancelled()


def _worker(tmp_path):
    from auto_amv.jobs.store import JobStore
    from auto_amv.jobs.worker import JobWorker

    settings = FixedSettings(root=tmp_path, config_path=CONFIG)
    store = JobStore(settings.jobs_dir)
    worker = JobWorker(settings, store)
    job = store.create()["id"]
    store.update(job, inputs={"videos": [], "audio": "a.wav"})
    return worker, store, job


def test_job_stops_cleanly(guard, tmp_path, monkeypatch):
    worker, store, job = _worker(tmp_path)
    render = store.directory(job) / "work" / "render"
    render.mkdir()
    (render / "clip_0000.mp4").write_bytes(b"x")

    class Runner:
        def __init__(self, config):
            pass

        def run(self, **_):
            guard.state["memory"] = (16 * GIB, GIB // 4)
            _wait_for_stop(guard)
            check_cancelled()

    monkeypatch.setattr("auto_amv.jobs.worker.PipelineRunner", Runner)
    worker._run_guard(job)
    record = store.get(job)
    assert record["status"] == "failed" and "記憶體" in record["error"]
    assert not (render / "clip_0000.mp4").exists()


def test_repeated_crashes_stop_recovery(guard, tmp_path, monkeypatch):
    worker, store, job = _worker(tmp_path)
    resumed = []
    monkeypatch.setattr(worker, "submit", resumed.append)
    for _ in range(2):
        machine.mark_running(job)
        machine.count_crash()
        worker.recover(startup=True)
    assert resumed == [job]
    assert store.get(job)["status"] == "failed"


def _layout(home):
    ids = {"app": "1.0.0", "runtime": "cuda-1", "tools": "t1"}
    for kind, name in ids.items():
        (home / "components" / kind / name).mkdir(parents=True)
    (home / "state").mkdir()
    (home / "state" / "current.json").write_text(json.dumps(ids))
    layout = launcher.load_layout(home)
    launcher.prepare_folders(layout)
    return layout


def test_preflight_caches_and_disables_gpu(tmp_path, monkeypatch):
    layout = _layout(tmp_path)
    calls = []
    monkeypatch.setattr(preflight, "check_tools", lambda _: calls.append("tools") or [])
    monkeypatch.setattr(preflight, "check_models", lambda _: [])
    monkeypatch.setattr(preflight, "_run_gpu_test", lambda _: calls.append("gpu") or False)
    monkeypatch.setattr(inference, "_nvidia_dirs", lambda: [tmp_path])
    monkeypatch.setattr(inference, "_cuda_ready", None)
    monkeypatch.setattr("auto_amv.core.resources.apply_thread_limits", lambda _: None)
    for name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
        monkeypatch.setenv(f"{name}_NUM_THREADS", "1")
    try:
        for _ in range(2):
            assert not preflight.prepare(layout, detected={"assessment": {"gpu_usable": True}}).limits.gpu
        assert calls == ["tools", "gpu"] and inference._cuda_ready is False
        assert preflight.report()["problems"]
        monkeypatch.setattr(preflight, "check_tools", lambda _: ["FFmpeg 缺少 ass"])
        (tmp_path / "state" / "selfcheck.json").unlink()
        with pytest.raises(RuntimeError, match="ass"):
            preflight.prepare(layout)
    finally:
        machine.install_guard(None)


def test_single_use_ticket(tmp_path, monkeypatch):
    from auto_amv.api.app import create_app

    layout = _layout(tmp_path)
    (layout.app / "frontend").mkdir()
    (layout.app / "frontend" / "index.html").write_text("app")
    settings = launcher.build_settings(layout, 18090, "s" * 32, 0)
    settings.config_path, settings.recover_jobs = CONFIG, False
    monkeypatch.setattr(web, "_ticket", None)
    ticket = web.issue_ticket()
    install_settings(settings)
    try:
        app = create_app()
        first, second = (TestClient(app, base_url="http://127.0.0.1:18090") for _ in range(2))
        assert first.get("/api/desktop/environment").status_code == 401
        assert first.get("/desktop/enter?token=" + "s" * 32).status_code == 401
        assert first.get(f"/desktop/enter?token={ticket}").status_code == 200
        assert first.get(f"/desktop/enter?token={ticket}").status_code == 200
        assert second.get(f"/desktop/enter?token={ticket}").status_code == 401
        assert first.get("/api/desktop/environment").status_code == 200
        assert first.get("/", headers={"host": "127.0.0.1:9999"}).status_code == 400
        assert second.post("/api/login", json={"token": "錯誤"}).status_code == 401
    finally:
        install_settings(None)
