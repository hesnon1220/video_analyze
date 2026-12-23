from fastapi.testclient import TestClient

from auto_amv.api.app import create_app
from auto_amv.core.settings import get_settings


def test_health() -> None:
    get_settings.cache_clear()
    client = TestClient(create_app())
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "ffmpeg" in payload
    assert payload["capabilities"]["character_fallback"] is True
    assert "yolo" in payload["capabilities"]
    assert payload["capabilities"]["structure_fallback"] is True
    assert payload["capabilities"]["shot_caption_fallback"] is True
    assert payload["capabilities"]["mcp_tools"] is True
    assert "llm" in payload["capabilities"]


def test_styles_and_job_list() -> None:
    client = TestClient(create_app())
    styles = client.get("/api/styles")
    assert styles.status_code == 200
    assert any(item["id"] == "fast" for item in styles.json()["styles"])
    assert any(item["id"] == "dense" for item in styles.json()["styles"])
    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    assert "jobs" in jobs.json()


def test_unknown_job_returns_404() -> None:
    client = TestClient(create_app())
    response = client.get("/api/jobs/" + "a" * 32)
    assert response.status_code == 404
    missing = client.get("/api/jobs/" + "a" * 32 + "/subtitles")
    assert missing.status_code == 404
