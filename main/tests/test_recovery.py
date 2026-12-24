import json
from pathlib import Path

from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker


def test_recover_resubmits_running_job(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / "main" / "configs"
    config_dir.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    config_dir.joinpath("default.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTO_AMV_RECOVER_JOBS", "true")
    get_settings.cache_clear()
    settings = get_settings()
    store = JobStore(settings.jobs_dir)
    record = store.create()
    job_id = record["id"]
    store.update(job_id, status="running", progress=41, message="評估畫面品質：video_05.mp4")
    submitted: list[str] = []
    worker = JobWorker(settings, store)
    monkeypatch.setattr(worker, "submit", lambda current: submitted.append(current))
    worker.recover(startup=True)
    restored = store.get(job_id)
    assert restored["status"] == "queued"
    assert "重新連線" in restored["message"]
    assert submitted == [job_id]


def test_shutdown_keeps_job_running(tmp_path, monkeypatch) -> None:
    from auto_amv.jobs.worker import _interrupted_by_shutdown

    assert _interrupted_by_shutdown(RuntimeError("cannot schedule new futures after interpreter shutdown"))


def test_recover_fails_interrupted_upload(tmp_path, monkeypatch) -> None:
    config_dir = tmp_path / "main" / "configs"
    config_dir.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    config_dir.joinpath("default.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTO_AMV_RECOVER_JOBS", "true")
    get_settings.cache_clear()
    settings = get_settings()
    store = JobStore(settings.jobs_dir)
    record = store.create()
    store.update(record["id"], status="uploading", message="已接收第 1 批素材")
    worker = JobWorker(settings, store)
    worker.recover(startup=True)
    restored = store.get(record["id"])
    assert restored["status"] == "failed"
    assert "重新" in (restored.get("error") or "")
    job_file = settings.jobs_dir / record["id"] / "job.json"
    assert json.loads(job_file.read_text(encoding="utf-8"))["status"] == "failed"
