from fastapi.testclient import TestClient

from auto_amv.api.app import create_app
from auto_amv.core.settings import get_settings


def _client_with_token(monkeypatch, token: str = "local-dev-token-01") -> TestClient:
    monkeypatch.setenv("AUTO_AMV_ACCESS_TOKEN", token)
    monkeypatch.setenv("AUTO_AMV_ENV", "development")
    monkeypatch.setenv("AUTO_AMV_ALLOWED_HOSTS", "testserver,localhost,127.0.0.1")
    get_settings.cache_clear()
    return TestClient(create_app())


def test_health_exposes_auth_flag() -> None:
    get_settings.cache_clear()
    client = TestClient(create_app())
    payload = client.get("/api/health").json()
    assert "auth_required" in payload
    assert client.get("/docs").status_code == 404


def test_protected_routes_require_token(monkeypatch) -> None:
    client = _client_with_token(monkeypatch)
    denied = client.get("/api/jobs")
    assert denied.status_code == 401
    allowed = client.get("/api/jobs", headers={"X-Access-Token": "local-dev-token-01"})
    assert allowed.status_code == 200
    get_settings.cache_clear()


def test_login_sets_httponly_cookie(monkeypatch) -> None:
    client = _client_with_token(monkeypatch)
    failed = client.post("/api/login", json={"token": "wrong-token"})
    assert failed.status_code == 401
    ok = client.post("/api/login", json={"token": "local-dev-token-01"})
    assert ok.status_code == 200
    cookie = ok.cookies.get("amv_session")
    assert cookie == "local-dev-token-01"
    listed = client.get("/api/jobs")
    assert listed.status_code == 200
    get_settings.cache_clear()


def test_security_headers_present() -> None:
    get_settings.cache_clear()
    client = TestClient(create_app())
    response = client.get("/api/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_reject_mismatched_upload_signature(tmp_path, monkeypatch) -> None:
    get_settings.cache_clear()
    client = TestClient(create_app())
    fake_video = tmp_path / "clip.mp4"
    fake_video.write_bytes(b"not-a-real-video-file-content-padding")
    fake_audio = tmp_path / "song.wav"
    fake_audio.write_bytes(b"RIFF" + b"\x00" * 64)
    response = client.post(
        "/api/jobs",
        files={
            "videos": ("clip.mp4", fake_video.read_bytes(), "video/mp4"),
            "audio": ("song.wav", fake_audio.read_bytes(), "audio/wav"),
        },
        data={"style": "balanced", "beats_per_cut": "4"},
    )
    assert response.status_code == 400
    assert "不一致" in response.json()["detail"]
