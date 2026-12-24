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
    assert payload["limits"]["max_videos"] >= 1
    assert payload["limits"]["max_upload_mb"] >= 1
    assert payload["limits"]["max_videos_per_batch"] >= 1
    assert payload["limits"]["max_batch_upload_mb"] >= 1
    assert payload["limits"]["max_batch_duration_sec"] >= 1
    assert payload["resources"]["logical_cpus"] >= 1
    assert payload["resources"]["worker_threads"] >= 1


def test_styles_and_job_list() -> None:
    client = TestClient(create_app())
    styles = client.get("/api/styles")
    assert styles.status_code == 200
    assert any(item["id"] == "fast" for item in styles.json()["styles"])
    assert any(item["id"] == "dense" for item in styles.json()["styles"])
    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    assert "jobs" in jobs.json()


def test_too_many_videos_explains_the_limit(monkeypatch) -> None:
    monkeypatch.setenv("AUTO_AMV_MAX_VIDEOS_PER_JOB", "2")
    get_settings.cache_clear()
    client = TestClient(create_app())
    response = client.post(
        "/api/jobs",
        files=[
            ("videos", ("a.mp4", b"aaaa", "video/mp4")),
            ("videos", ("b.mp4", b"bbbb", "video/mp4")),
            ("videos", ("c.mp4", b"cccc", "video/mp4")),
            ("audio", ("song.wav", b"RIFF", "audio/wav")),
        ],
        data={"style": "balanced", "beats_per_cut": "0"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "一次最多 2 部影片，這次選了 3 部"


def test_append_videos_requires_uploading_job() -> None:
    client = TestClient(create_app())
    response = client.post(
        "/api/jobs/" + "a" * 32 + "/videos",
        files=[("videos", ("a.mp4", b"aaaa", "video/mp4"))],
    )
    assert response.status_code == 404


def _write_clip(path, color: str) -> None:
    import subprocess

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=1",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_staged_upload_accepts_multiple_batches(tmp_path) -> None:
    import shutil

    if shutil.which("ffmpeg") is None:
        return
    get_settings.cache_clear()
    client = TestClient(create_app())
    first = tmp_path / "a.mp4"
    second = tmp_path / "b.mp4"
    audio = tmp_path / "song.wav"
    _write_clip(first, "red")
    _write_clip(second, "blue")
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1", str(audio)],
        check=True,
        capture_output=True,
    )
    created = client.post(
        "/api/jobs",
        files=[
            ("videos", ("a.mp4", first.read_bytes(), "video/mp4")),
            ("audio", ("song.wav", audio.read_bytes(), "audio/wav")),
        ],
        data={"style": "balanced", "beats_per_cut": "0", "defer_start": "true"},
    )
    assert created.status_code == 200
    job = created.json()
    assert job["status"] == "uploading"
    appended = client.post(
        f"/api/jobs/{job['id']}/videos",
        files=[("videos", ("b.mp4", second.read_bytes(), "video/mp4"))],
    )
    assert appended.status_code == 200
    assert len(appended.json()["inputs"]["videos"]) == 2
    assert appended.json()["status"] == "uploading"
    from auto_amv.jobs.store import JobStore

    JobStore(get_settings().jobs_dir).update(
        job["id"],
        status="failed",
        message="測試結束",
        error="驗收測試未開始剪輯",
    )
    get_settings.cache_clear()


def test_unknown_job_returns_404() -> None:
    client = TestClient(create_app())
    response = client.get("/api/jobs/" + "a" * 32)
    assert response.status_code == 404
    missing = client.get("/api/jobs/" + "a" * 32 + "/subtitles")
    assert missing.status_code == 404
