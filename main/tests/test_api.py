from fastapi.testclient import TestClient

from auto_amv.api.app import create_app


def test_health() -> None:
    client = TestClient(create_app())
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "ffmpeg" in payload


def test_unknown_job_returns_404() -> None:
    client = TestClient(create_app())
    response = client.get("/api/jobs/" + "a" * 32)
    assert response.status_code == 404
