import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_amv.api.analysis import load_analysis_notes, load_public_analysis
from auto_amv.api.app import create_app
from auto_amv.core import runtime_config
from auto_amv.core.model_features import FEATURES
from auto_amv.core.project_settings import build_project_config, snapshot_config
from auto_amv.core.runtime_config import apply_pipeline_overlay, apply_settings_update, load_overlay
from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker

NOTE = "GPU 記憶體不足，鏡頭切割改用 CPU"
ALL_AUTO = {name: "auto" for name in FEATURES}


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = tmp_path / "main" / "configs"
    config.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "configs" / "default.yaml", config / "default.yaml")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTO_AMV_RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.setenv("AUTO_AMV_ENABLE_GPU", "true")
    monkeypatch.setattr(runtime_config, "cuda_available", lambda: False)
    get_settings.cache_clear()
    client = TestClient(create_app())
    settings = get_settings()
    store = JobStore(settings.jobs_dir)
    return {"client": client, "settings": settings, "store": store, "worker": JobWorker(settings, store)}


def test_features_roundtrip(env):
    client = env["client"]
    payload = client.get("/api/settings").json()
    assert payload["features"] == ALL_AUTO
    assert payload["features_auto"] == {"text_detect": True, "beat_this": True, "transnet": False, "semantic": False}

    saved = client.post("/api/settings", json={"features": {"transnet": "on", "beat_this": False}})
    assert saved.status_code == 200
    client.post("/api/settings", json={"features": {"semantic": "OFF"}})
    expected = {**ALL_AUTO, "transnet": "on", "beat_this": "off", "semantic": "off"}
    assert client.get("/api/settings").json()["features"] == expected

    config = apply_pipeline_overlay(env["settings"].pipeline_config(), load_overlay(env["settings"]))
    assert {name: config["features"][name] for name in FEATURES} == expected
    assert "songformer" in config["features"]

    assert client.post("/api/settings/reset").json()["features"] == ALL_AUTO


def test_features_auto_follows_gpu(env, monkeypatch):
    monkeypatch.setattr(runtime_config, "cuda_available", lambda: True)
    client = env["client"]
    assert client.get("/api/settings").json()["features_auto"] == {name: True for name in FEATURES}
    saved = client.post("/api/settings", json={"resources": {"enable_gpu": False}}).json()
    assert saved["features_auto"]["transnet"] is False


def test_health_reports_the_models_in_use(env, monkeypatch):
    from auto_amv.pipeline import capabilities

    monkeypatch.setattr(capabilities, "_model_ready", lambda name, folders: name != "text_detect")
    client = env["client"]

    def in_use():
        found = client.get("/api/health").json()["capabilities"]
        return {name for name in FEATURES if found[name]}

    assert in_use() == {"beat_this"}
    client.post("/api/settings", json={"features": {"transnet": "on", "beat_this": "off", "text_detect": "on"}})
    assert in_use() == {"transnet"}


@pytest.mark.parametrize(
    "payload",
    [
        {"features": {"transnet": "maybe"}},
        {"features": {"transnet": None}},
        {"features": {"transnet": 1}},
        {"features": {"songformer": "on"}},
        {"features": ["on"]},
        {"features": "on"},
        {"features_auto": {"transnet": True}},
    ],
)
def test_features_reject_invalid(env, payload):
    assert env["client"].post("/api/settings", json=payload).status_code == 400
    assert "features" not in load_overlay(env["settings"])


def test_overlay_ignores_damaged_features():
    base = {"features": {"transnet": False}}
    assert apply_pipeline_overlay(base, {"features": {"transnet": "?", "yolo": "on"}}) == base
    assert apply_pipeline_overlay({}, {"features": {"semantic": "on"}}) == {"features": {"semantic": "on"}}


def _fake_runner(monkeypatch, seen, analysis_only):
    class Runner:
        def __init__(self, config):
            seen.append(config)

        def run(self, work_dir, output_path, **_):
            _json(work_dir / "analysis_notes.json", [NOTE])
            rhythm = {"bpm": 120, "duration": 8}
            if analysis_only:
                return {"analysis_only": True, "rhythm": rhythm, "lyrics": []}
            output_path.write_bytes(b"film")
            return {"rhythm": rhythm, "plan": {"clip_count": 1}, "lyrics": []}

    monkeypatch.setattr("auto_amv.jobs.worker.PipelineRunner", Runner)


@pytest.mark.parametrize("analysis_only", [True, False])
@pytest.mark.parametrize("legacy", [None, {"transnet": False, "beat_this": False, "songformer": False}, "current"])
def test_project_job_uses_current_features(env, monkeypatch, analysis_only, legacy):
    settings, store, worker = env["settings"], env["store"], env["worker"]
    apply_settings_update(settings, {"features": {"text_detect": "off"}})
    snapshot = snapshot_config(settings)
    if legacy is None:
        snapshot.pop("features")
    elif legacy != "current":
        snapshot["features"] = legacy
    job_id = store.create()["id"]
    _json(store.directory(job_id) / "pipeline_snapshot.json", snapshot)
    store.update(job_id, project_id="p1", status="queued", inputs={"videos": [], "audio": "a.wav"})

    # Changed after the job was queued.
    apply_settings_update(settings, {"features": {"text_detect": "auto", "semantic": "on"}})
    expected = {**ALL_AUTO, "semantic": "on"}

    seen = []
    _fake_runner(monkeypatch, seen, analysis_only)
    worker._run(job_id)
    record = store.get(job_id)
    assert record["status"] == "succeeded", record.get("error")
    assert record["result"]["analysis_notes"] == [NOTE]
    for config in (seen[0], worker._job_config(record)[0]):
        assert {name: config["features"][name] for name in FEATURES} == expected
        assert "enable_transnet" not in config["runtime"]
        assert "enable_beat_this" not in config["runtime"]


def test_build_project_config_keeps_snapshot_by_default():
    snapshot = {"features": {"transnet": "on"}}
    assert build_project_config(snapshot, "balanced", {})["features"] == {"transnet": "on"}


def _scenes():
    base = {"start_time": 0.0, "end_time": 2.0, "duration": 2.0, "caption": "海邊"}
    return [
        {
            "id": "video_00",
            "info": {"duration": 4.0, "fps": 10.0},
            "scenes": [
                {**base, "id": 0, "caption_source": "siglip", "scene_method": "transnet", "text_method": "ppocr",
                 "tags": ["海邊", "夜晚", 3], "text_samples": [[0.5, 0.1]], "embedding": [0.1, 0.2]},
                {**base, "id": 1, "start_time": 2.0, "end_time": 4.0, "caption_source": "heuristic"},
            ],
        },
        {"id": "video_01", "text_method": "rules", "scenes": []},
        {"id": "video_02", "scenes": []},
    ]


def test_public_analysis_exposes_model_results(tmp_path):
    work = tmp_path / "work"
    _json(work / "rhythm.json", {"bpm": 120})
    _json(work / "scenes.json", _scenes())
    assert load_public_analysis(tmp_path)["notes"] == []
    _json(work / "analysis_notes.json", [NOTE, NOTE, "", 5])
    payload = load_public_analysis(tmp_path)
    assert payload["notes"] == [NOTE]
    assert [video["text_method"] for video in payload["videos"]] == ["ppocr", "rules", "none"]
    assert payload["videos"][0]["caption_source"] == "siglip"
    assert [scene["tags"] for scene in payload["scenes"]] == [["海邊", "夜晚"], []]
    dumped = json.dumps(payload)
    assert "text_samples" not in dumped and "embedding" not in dumped


@pytest.mark.parametrize("content", [b"{broken", b'{"a": 1}', b"\xff\xfe\x00"])
def test_damaged_notes_are_ignored(tmp_path, content):
    (tmp_path / "analysis_notes.json").write_bytes(content)
    assert load_analysis_notes(tmp_path) == []


def test_materials_expose_notes_and_tags(env):
    client, store = env["client"], env["store"]
    job_id = store.create()["id"]
    work = store.directory(job_id) / "work"
    _json(work / "rhythm.json", {"bpm": 120, "duration": 8})
    _json(work / "scenes.json", _scenes()[:1])
    _json(work / "analysis_notes.json", [NOTE])
    store.update(job_id, status="succeeded", inputs={"videos": ["video_00.mp4"], "audio": "a.wav"},
                 result={"duration": 8.0, "analysis_notes": [NOTE]})
    project = client.get("/api/projects").json()["projects"][0]
    assert project["job"]["result"]["analysis_notes"] == [NOTE]
    response = client.get(f"/api/projects/{project['id']}/materials")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["notes"] == [NOTE]
    assert [item["tags"] for item in payload["materials"]] == [["海邊", "夜晚"], []]
    assert "text_samples" not in response.text and "embedding" not in response.text
