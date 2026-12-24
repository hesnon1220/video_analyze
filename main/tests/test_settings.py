import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from auto_amv.api.app import create_app
from auto_amv.core.settings import get_settings


def _client(tmp_path, monkeypatch) -> TestClient:
    config_dir = tmp_path / "main" / "configs"
    config_dir.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    shutil.copy(source, config_dir / "default.yaml")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(tmp_path))
    get_settings.cache_clear()
    return TestClient(create_app())


def test_settings_hide_api_key(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    saved = client.post(
        "/api/settings",
        json={
            "llm": {
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4o-mini",
                "api_key": "secret-test-key",
                "director_mode": "llm_mcp",
            }
        },
    )
    assert saved.status_code == 200
    payload = client.get("/api/settings").json()
    assert payload["llm"]["api_key_set"] is True
    assert "secret-test-key" not in saved.text
    assert "secret-test-key" not in client.get("/api/settings").text
    assert "api_key" not in payload["llm"]


def test_settings_reject_private_llm_url(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    response = client.post("/api/settings", json={"llm": {"base_url": "http://10.0.0.8/v1"}})
    assert response.status_code == 400


def test_llm_connection_requires_key(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    response = client.post("/api/settings/llm/test", json={})
    assert response.status_code == 200
    assert response.json()["ok"] is False


def test_settings_roundtrip_resources(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    response = client.post(
        "/api/settings",
        json={"resources": {"cpu_threads": 2, "enable_gpu": False}},
    )
    assert response.status_code == 200
    payload = response.json()["resources"]
    assert payload["cpu_threads"] == 2
    assert payload["enable_gpu"] is False
    assert payload["worker_threads"] >= 1
    assert payload["gpu_enabled"] is False


def test_settings_roundtrip_output(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    payload = client.get("/api/settings").json()["render"]
    assert payload["width"] == 1280
    assert payload["height"] == 720
    assert payload["fps"] == "source"
    assert payload["video_codec"] == "libx264"
    assert payload["audio_codec"] == "aac"
    assert payload["container"] == "mp4"
    assert payload["crf"] == 18
    assert payload["preset"] == "medium"
    response = client.post(
        "/api/settings",
        json={"render": {"width": 1920, "height": 1080, "fps": "30", "crf": 20, "preset": "fast"}},
    )
    assert response.status_code == 200
    saved = response.json()["render"]
    assert saved["width"] == 1920
    assert saved["height"] == 1080
    assert saved["fps"] == "30"
    assert saved["crf"] == 20
    rejected = client.post(
        "/api/settings",
        json={"render": {"container": "webm", "video_codec": "libx264", "audio_codec": "aac"}},
    )
    assert rejected.status_code == 400


def test_settings_roundtrip_editing(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    response = client.post(
        "/api/settings",
        json={"editing": {"hold_min_sec": 3.0, "hold_target_sec": 4.2, "hold_max_sec": 5.0}},
    )
    assert response.status_code == 200
    assert response.json()["editing"]["hold_target_sec"] == 4.2
    assert response.json()["editing"]["holds_locked"] is True
