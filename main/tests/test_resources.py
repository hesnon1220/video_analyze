from auto_amv.core.resources import SCENE_WORKER_CAP, plan_resources
from auto_amv.pipeline.scene_pool import map_scene_chunks


def test_plan_resources_respects_thread_quota(monkeypatch) -> None:
    monkeypatch.setattr("auto_amv.core.resources.logical_cpus", lambda: 8)
    monkeypatch.setattr("auto_amv.core.resources.cpu_percent", lambda sample_sec=0.12: 10.0)
    plan = plan_resources(cpu_threads=3, enable_gpu=True, gpu_available=True, sample=True)
    assert plan["quota"] == 3
    assert plan["worker_threads"] == 3
    assert plan["gpu_enabled"] is True


def test_plan_resources_caps_auto_workers(monkeypatch) -> None:
    monkeypatch.setattr("auto_amv.core.resources.logical_cpus", lambda: 20)
    monkeypatch.setattr("auto_amv.core.resources.cpu_percent", lambda sample_sec=0.12: 8.0)
    plan = plan_resources(cpu_threads=0, enable_gpu=True, gpu_available=True, sample=True)
    assert plan["worker_threads"] == SCENE_WORKER_CAP
    assert plan["worker_cap"] == SCENE_WORKER_CAP


def test_plan_resources_reduces_workers_when_cpu_is_busy(monkeypatch) -> None:
    monkeypatch.setattr("auto_amv.core.resources.logical_cpus", lambda: 8)
    monkeypatch.setattr("auto_amv.core.resources.cpu_percent", lambda sample_sec=0.12: 88.0)
    plan = plan_resources(cpu_threads=0, enable_gpu=False, gpu_available=True, sample=True)
    assert plan["worker_threads"] == 1
    assert plan["gpu_enabled"] is False


def test_map_scene_chunks_keeps_scene_order() -> None:
    scenes = [{"id": index} for index in range(5)]

    def process(_path, chunk):
        return [{"id": item["id"], "ok": True} for item in chunk]

    mapped = map_scene_chunks(None, scenes, process, workers=3)
    assert [item["id"] for item in mapped] == [0, 1, 2, 3, 4]
