import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_amv.core import machine
from auto_amv.core.cancellation import JobCancelled, cancellation_scope, check_cancelled, guard_scope
from auto_amv.core.settings import FixedSettings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker
from auto_amv.pipeline import captions, detection, features
from auto_amv.pipeline.scene_pool import map_scene_chunks

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SCENES = [{"id": i, "start_time": i * 0.1, "end_time": i * 0.1 + 0.1} for i in range(40)]


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
    for i in range(40):
        writer.write(np.full((90, 160, 3), i * 6, np.uint8))
    writer.release()
    return path


@pytest.fixture
def job(tmp_path):
    settings = FixedSettings(root=tmp_path, config_path=CONFIG)
    store = JobStore(settings.jobs_dir)
    worker = JobWorker(settings, store)
    job_id = store.create()["id"]
    store.update(job_id, project_id="p1", inputs={"videos": [], "audio": "a.wav"})
    return worker, store, job_id


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("module, stage, step", [
    (features, "score_scenes", "_sample_scene_frames"),
    (features, "refresh_scene_text", "_sample_scene_frames"),
    (captions, "describe_scenes", "_sample_frames"),
    (detection, "score_characters", "score_character_frame"),
])
def test_scene_stages_stop_midway(tmp_path, video, monkeypatch, workers, module, stage, step):
    flag = tmp_path / "cancel.requested"
    original = getattr(module, step)
    calls = []
    monkeypatch.setattr(features, "scene_text_flags", lambda *a, **k: {"text_score": 0.0, "has_text": False})

    def cancelling(*args):
        calls.append(1)
        flag.write_text("1")
        return original(*args)

    monkeypatch.setattr(module, step, cancelling)
    with cancellation_scope(flag), pytest.raises(JobCancelled):
        getattr(module, stage)(video, SCENES, {"runtime": {"worker_threads": workers}})
    assert len(calls) <= workers


def test_resource_stop_reaches_scene_workers(monkeypatch):
    monkeypatch.setattr(machine, "stop_reason", lambda: "full")

    def work(_path, chunk):
        assert threading.current_thread().name.startswith("amv-scene")
        check_cancelled()
        return chunk

    with guard_scope(), pytest.raises(machine.ResourceInterrupt):
        map_scene_chunks(None, SCENES, work, 2)
    assert map_scene_chunks(None, SCENES, work, 2) == SCENES


def test_cancel_from_scene_worker_ends_job(job, monkeypatch):
    worker, store, job_id = job

    class Runner:
        def __init__(self, config):
            pass

        def run(self, progress, **_):
            worker.cancel(job_id)
            map_scene_chunks(None, SCENES, lambda _path, chunk: progress(30, "still working") or chunk, 2)
            raise AssertionError("cancellation was ignored")

    monkeypatch.setattr("auto_amv.jobs.worker.PipelineRunner", Runner)
    worker._run(job_id)
    record = store.get(job_id)
    assert record["status"] == "cancelled" and not record["cancel_requested"]


def test_cancel_survives_restart(job, monkeypatch):
    worker, store, job_id = job
    store.update(job_id, status="running")
    worker.cancel(job_id)
    monkeypatch.setattr(worker.settings, "recover_jobs", True)
    monkeypatch.setattr(worker, "submit", lambda _: pytest.fail("cancelled job was resumed"))
    worker.recover(startup=True)
    assert store.get(job_id)["status"] == "cancelled"
