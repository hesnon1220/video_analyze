from __future__ import annotations

import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_amv.api.app import create_app
from auto_amv.core.runtime_config import load_overlay, save_overlay
from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.jobs.worker import JobWorker


def _json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    root = tmp_path_factory.mktemp("project-media")
    video = root / "video.mp4"
    audio = root / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x120:d=12:r=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=8", str(audio)],
        check=True, capture_output=True,
    )
    return {"video": video.read_bytes(), "audio": audio.read_bytes()}


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = tmp_path / "main" / "configs"
    config.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "configs" / "default.yaml", config / "default.yaml")
    monkeypatch.setenv("AUTO_AMV_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTO_AMV_RECOVER_JOBS", "false")
    monkeypatch.setenv("AUTO_AMV_RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.setenv("AUTO_AMV_ENABLE_DEMUCS", "false")
    monkeypatch.setenv("AUTO_AMV_ENABLE_GPU", "false")
    get_settings.cache_clear()
    submitted = []
    monkeypatch.setattr(JobWorker, "submit", lambda self, job_id: submitted.append(job_id))
    app = create_app()
    settings = get_settings()
    client = TestClient(app)
    yield {
        "client": client,
        "settings": settings,
        "store": JobStore(settings.jobs_dir),
        "submitted": submitted,
        "app": app,
        "root": tmp_path,
    }
    get_settings.cache_clear()


def create(env, name="專案", mode="balanced"):
    response = env["client"].post("/api/projects", json={"name": name, "edit_mode": mode})
    assert response.status_code == 200, response.text
    return response.json()


def upload(env, project_id, media):
    response = env["client"].post(
        f"/api/projects/{project_id}/inputs",
        files=[
            ("videos", ("原始影片.mp4", media["video"], "video/mp4")),
            ("audio", ("歌曲.wav", media["audio"], "audio/wav")),
            ("lyrics", ("歌詞.txt", "第一句".encode(), "text/plain")),
        ],
    )
    assert response.status_code == 200, response.text
    return response.json()


def analyzed(env, media, planned=True):
    project = create(env)
    upload(env, project["id"], media)
    response = env["client"].post(
        f"/api/projects/{project['id']}/start",
        json={"mode": "direct" if planned else "analyze"},
    )
    assert response.status_code == 200, response.text
    project = response.json()
    job_id = project["active_job_id"]
    directory = env["store"].directory(job_id)
    work = directory / "work"
    video = directory / "input" / "video_00.mp4"
    scenes = [
        {
            "id": index,
            "start_time": float(index * 2),
            "end_time": float(index * 2 + 2),
            "duration": 2.0,
            "caption": f"鏡頭 {index}",
            "shot_scale": "medium",
            "character_score": 0.2,
            "visual_score": 0.9 - index * 0.1,
        }
        for index in range(6)
    ]
    _json(work / "scenes.json", [{
        "id": "video_00",
        "path": str(video),
        "info": {"duration": 12.0, "fps": 10.0},
        "scenes": scenes,
    }])
    _json(work / "rhythm.json", {
        "bpm": 120,
        "duration": 8.0,
        "beat_interval": 0.5,
        "beat_times": [index * 0.5 for index in range(1, 16)],
        "sections": [{"start": 0, "end": 8, "label": "verse"}],
    })
    if planned:
        clips = []
        for index in range(4):
            clips.append({
                "index": index,
                "timeline_start": float(index * 2),
                "timeline_end": float(index * 2 + 2),
                "video_id": "video_00",
                "video_path": str(video),
                "scene_id": index,
                "source_start": float(index * 2),
                "source_duration": 2.0,
                "transition": "cut",
                "section": "verse",
            })
        _json(work / "edit_decision.json", {"audio_duration": 8.0, "clips": clips, "clip_count": 4})
        exported = env["settings"].exports_dir / job_id
        exported.mkdir(parents=True, exist_ok=True)
        (exported / "film.mp4").write_bytes(media["video"])
        env["store"].update(job_id, status="succeeded", progress=100, result={"output": "film.mp4", "duration": 8.0})
    else:
        env["store"].update(
            job_id,
            status="succeeded",
            progress=100,
            analysis_only=True,
            analysis_completed=True,
            phase="analyzed",
            result={"analysis_only": True, "duration": 8.0},
        )
    return project["id"], job_id, directory


def test_project_lifecycle_and_isolation(env):
    client = env["client"]
    first = create(env, "第一個", "fast")
    second = create(env, "第二個", "lyrical")
    assert first["status"] == "draft"
    assert first["job"] is None
    url = f"/api/projects/{first['id']}"
    patched = client.patch(url, json={
        "name": "改名",
        "edit_mode": "dense",
        "editor_state": {"zoom": 80},
        "revision": first["revision"],
    })
    assert patched.status_code == 200, patched.text
    assert patched.json()["editor_state"]["zoom"] == 80
    assert client.patch(url, json={"name": "衝突", "revision": first["revision"]}).status_code == 409
    assert client.get(f"/api/projects/{second['id']}").json()["edit_mode"] == "lyrical"

    assert client.post(url + "/status", json={"status": "in_progress"}).json()["status"] == "in_progress"
    archived = client.post(url + "/status", json={"status": "archived"}).json()
    assert archived["status"] == "archived"
    assert archived["previous_status"] == "in_progress"
    assert client.patch(url, json={"name": "不可修改"}).status_code == 409
    assert client.post(url + "/status", json={"status": "restore"}).json()["status"] == "in_progress"

    assert client.delete(url + "/permanent").status_code == 409
    assert client.delete(url).json()["status"] == "trashed"
    assert client.post(url + "/start", json={"mode": "direct"}).status_code == 409
    assert client.delete(url + "/permanent").json() == {"ok": True}
    assert client.get(url).status_code == 404
    assert client.get("/api/projects/not-a-project").status_code == 404
    assert [item["id"] for item in client.get("/api/projects").json()["projects"]] == [second["id"]]


def test_draft_uploads_persist_and_settings_are_snapshots(env, media):
    client = env["client"]
    settings = env["settings"]
    save_overlay(settings, {"render": {"subtitle_size": 64}, "llm": {"api_key": "private-test-key"}})
    project = create(env)
    pid = project["id"]
    assert project["settings"]["params"]["render"]["subtitle_size"] == 64
    save_overlay(settings, {"render": {"subtitle_size": 30}, "llm": {"api_key": "private-test-key"}})

    project = upload(env, pid, media)
    assert project["inputs"]["videos"][0]["original_name"] == "原始影片.mp4"
    assert project["inputs"]["audio"]["duration"] == pytest.approx(8.0, abs=0.1)
    assert project["active_job_id"] is None

    response = client.post(
        f"/api/projects/{pid}/inputs",
        files=[
            ("videos", ("second.mp4", media["video"], "video/mp4")),
            ("audio", ("replacement.wav", media["audio"], "audio/wav")),
        ],
    )
    assert response.status_code == 200, response.text
    assert len(response.json()["inputs"]["videos"]) == 2
    assert response.json()["inputs"]["audio"]["original_name"] == "replacement.wav"

    bad = client.post(
        f"/api/projects/{pid}/inputs",
        files=[
            ("videos", ("third.mp4", media["video"], "video/mp4")),
            ("videos", ("bad.mp4", b"bad", "video/mp4")),
        ],
    )
    assert bad.status_code == 400
    reopened = TestClient(create_app()).get(f"/api/projects/{pid}").json()
    assert len(reopened["inputs"]["videos"]) == 2

    removed = client.delete(f"/api/projects/{pid}/inputs/videos/0")
    assert removed.status_code == 200
    assert removed.json()["inputs"]["videos"][0]["original_name"] == "second.mp4"
    assert client.delete(f"/api/projects/{pid}/inputs/lyrics/0").json()["inputs"]["lyrics"] is None

    started = client.post(f"/api/projects/{pid}/start", json={"mode": "analyze"})
    assert started.status_code == 200, started.text
    started = started.json()
    assert started["status"] == "in_progress"
    job_id = started["active_job_id"]
    assert started["job"]["project_id"] == pid
    directory = env["store"].directory(job_id)
    project_input = settings.output_dir / "projects" / pid / "input" / started["inputs"]["videos"][0]["name"]
    assert os.path.samefile(project_input, directory / "input" / "video_00.mp4")

    worker = JobWorker(settings, env["store"])
    config, _ = worker._job_config(env["store"].get(job_id))
    assert config["render"]["subtitle_size"] == 64
    stored = (settings.output_dir / "projects" / pid / "project.json").read_text(encoding="utf-8")
    assert "private-test-key" not in stored
    assert "private-test-key" not in (directory / "pipeline_snapshot.json").read_text(encoding="utf-8")
    assert load_overlay(settings)["render"]["subtitle_size"] == 30

    assert client.patch(f"/api/projects/{pid}", json={"name": "忙碌"}).status_code == 409
    assert client.delete(f"/api/projects/{pid}").status_code == 409
    cancelled = client.post(f"/api/projects/{pid}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["job"]["status"] == "cancelled"
    assert client.delete(f"/api/projects/{pid}").status_code == 200


def test_legacy_migration_is_idempotent_and_keeps_files(env, media):
    client = env["client"]
    store = env["store"]
    jobs = []
    for index in range(22):
        job = store.create()
        directory = store.directory(job["id"])
        (directory / "input" / "song.wav").write_bytes(media["audio"])
        store.update(
            job["id"],
            status="succeeded" if index == 0 else "failed",
            inputs={"videos": [], "audio": "song.wav", "lyrics": None, "style": "fast"},
            result={"duration": 8.0},
        )
        jobs.append(job["id"])
    original = (store.directory(jobs[0]) / "job.json").read_bytes()
    service = env["app"].state.projects
    assert service.migrate() == 22
    assert service.migrate() == 0
    projects = client.get("/api/projects").json()["projects"]
    assert len(projects) == 22
    first = client.get(f"/api/projects/{jobs[0]}").json()
    assert first["name"] == "song"
    assert first["status"] == "review"
    assert first["edit_mode"] == "fast"
    assert first["inputs"]["audio"] == {
        "name": "song.wav", "original_name": "song.wav", "bytes": len(media["audio"]), "duration": 8.0,
    }
    assert (store.directory(jobs[0]) / "job.json").read_bytes() == original
    assert client.delete(f"/api/projects/{jobs[0]}").status_code == 200
    assert client.delete(f"/api/projects/{jobs[0]}/permanent").status_code == 200
    assert service.migrate() == 0
    assert not store.directory(jobs[0]).exists()
    assert store.directory(jobs[1]).exists()


def test_duplicate_is_independent_and_deletion_is_scoped(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    response = client.put(
        f"/api/projects/{pid}/materials",
        json={"materials": [{"video_id": "video_00", "scene_id": 5, "start_time": 10, "end_time": 12, "status": "excluded"}]},
    )
    assert response.status_code == 200, response.text
    copied = client.post(f"/api/projects/{pid}/duplicate")
    assert copied.status_code == 200, copied.text
    copied = copied.json()
    copy_id = copied["id"]
    copy_job = copied["active_job_id"]
    assert copy_id != pid and copy_job != job_id
    copy_dir = env["store"].directory(copy_job)
    plan = _read(copy_dir / "work" / "edit_decision.json")
    assert copy_job in plan["clips"][0]["video_path"]
    assert job_id not in json.dumps(_read(copy_dir / "work" / "scenes.json"))
    assert _read(copy_dir / "work" / "scene_overrides.json")["job_id"] == copy_job

    reset = client.put(
        f"/api/projects/{copy_id}/materials",
        json={"materials": [{"video_id": "video_00", "scene_id": 5, "reset": True}]},
    )
    assert reset.status_code == 200
    assert _read(directory / "work" / "scene_overrides.json")["scenes"][0]["status"] == "excluded"

    assert client.get(f"/api/projects/{copy_id}/media/video_00?job_id={job_id}").status_code == 404
    assert client.get(f"/api/projects/{copy_id}/cuts?job_id={job_id}").status_code == 404

    client.delete(f"/api/projects/{pid}")
    assert client.delete(f"/api/projects/{pid}/permanent").json() == {"ok": True}
    assert not directory.exists()
    assert not (env["settings"].exports_dir / job_id).exists()
    assert copy_dir.exists()
    assert client.get(f"/api/projects/{copy_id}/media/video_00").status_code == 200
    assert client.get(f"/api/projects/{copy_id}").json()["has_film"] is True


def test_cuts_replanning_preserves_locked_segments(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    cuts = client.get(url + "/cuts").json()
    assert len(cuts["segments"]) == 4
    original_plan = (directory / "work" / "edit_decision.json").read_bytes()

    segments = deepcopy(cuts["segments"])
    locked = deepcopy(segments[3])
    segments[3]["locked"] = True
    first = segments[0]
    second = segments[1]
    segments = [
        {**first, "end": 1.5, "origin": "manual"},
        {**second, "start": 1.5, "end": 3.0, "origin": "manual"},
        {**segments[2], "start": 3.0, "end": 4.5, "origin": "manual"},
        {"id": "new_part", "start": 4.5, "end": 6.0, "origin": "manual", "preferred_video_id": "video_00", "preferred_scene_id": 5},
        segments[3],
    ]
    saved = client.put(url + "/cuts", json={"revision": cuts["revision"], "segments": segments})
    assert saved.status_code == 200, saved.text
    assert saved.json()["pending"] is True
    assert (directory / "work" / "edit_decision.json").read_bytes() == original_plan
    assert client.put(url + "/cuts", json={"revision": cuts["revision"], "segments": segments}).status_code == 409

    submitted = len(env["submitted"])
    replanned = client.post(url + "/replan", json={"mode": "cuts"})
    assert replanned.status_code == 200, replanned.text
    assert replanned.json()["cuts"]["pending"] is False
    assert len(env["submitted"]) == submitted
    clips = _read(directory / "work" / "edit_decision.json")["clips"]
    assert [(clip["timeline_start"], clip["timeline_end"]) for clip in clips] == [
        (segment["start"], segment["end"]) for segment in segments
    ]
    assert clips[-1]["segment_id"] == locked["id"]
    assert clips[-1]["scene_id"] == 3
    assert clips[-1]["source_start"] == 6.0
    assert clips[3]["scene_id"] == 5

    public = client.get(f"/api/jobs/{job_id}/review").json()
    assert public["clips"][-1]["locked"] is True
    assert public["clips"][-1]["segment_id"] == locked["id"]

    changed = deepcopy(replanned.json()["cuts"]["segments"])
    changed[-2]["end"] = 6.5
    changed[-1]["start"] = 6.5
    assert client.put(url + "/cuts", json={"segments": changed}).status_code == 409

    reset = client.post(url + "/cuts/reset", json={"keep_manual": True})
    assert reset.status_code == 200, reset.text
    assert reset.json()["segments"][-1]["id"] == locked["id"]
    reset_all = client.post(url + "/cuts/reset", json={"keep_manual": False})
    assert reset_all.status_code == 200, reset_all.text
    assert reset_all.json()["segments"][0]["start"] == 0
    assert reset_all.json()["segments"][-1]["end"] == 8


def test_material_drafts_splits_and_conflicts(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    original_scenes = (directory / "work" / "scenes.json").read_bytes()
    original_plan = (directory / "work" / "edit_decision.json").read_bytes()

    response = client.put(url + "/materials", json={"materials": [
        {"video_id": "video_00", "scene_id": 0, "start_time": 0, "end_time": 2, "status": "excluded", "note": "不要"},
        {"video_id": "video_00", "scene_id": 4, "start_time": 8, "end_time": 10, "status": "preferred"},
    ]})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["pending"] is True
    assert data["materials"][0]["affected"] is True
    assert data["materials"][0]["used"] == [0]
    assert (directory / "work" / "edit_decision.json").read_bytes() == original_plan
    assert client.post(url + "/render", json={}).status_code == 409

    replanned = client.post(url + "/replan", json={"mode": "materials"})
    assert replanned.status_code == 200, replanned.text
    clips = _read(directory / "work" / "edit_decision.json")["clips"]
    assert clips[0]["scene_id"] == 4
    assert [clip["scene_id"] for clip in clips[1:]] == [1, 2, 3]
    assert client.get(url + "/materials").json()["pending"] is False

    cuts = client.get(url + "/cuts").json()["segments"]
    cuts[1]["locked"] = True
    assert client.put(url + "/cuts", json={"segments": cuts}).status_code == 200
    client.put(url + "/materials", json={"materials": [
        {"video_id": "video_00", "scene_id": 1, "start_time": 2, "end_time": 4, "status": "excluded"},
    ]})
    before = (directory / "work" / "edit_decision.json").read_bytes()
    conflict = client.post(url + "/replan", json={"mode": "materials"})
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["conflicts"][0]["segment_id"] == cuts[1]["id"]
    assert (directory / "work" / "edit_decision.json").read_bytes() == before

    cuts[1]["locked"] = False
    assert client.put(url + "/cuts", json={"segments": cuts}).status_code == 200
    restored = client.put(url + "/materials", json={"materials": [
        {"video_id": "video_00", "scene_id": 1, "reset": True},
        {
            "video_id": "video_00", "scene_id": 5, "start_time": 10, "end_time": 12,
            "status": "preferred",
            "parts": [{"start_time": 10, "end_time": 11}, {"start_time": 11, "end_time": 12}],
        },
    ]})
    assert restored.status_code == 200, restored.text
    assert restored.json()["materials"][1]["status"] == "available"

    # Use both halves of a split scene in two separate timeline segments.
    current = client.get(url + "/cuts").json()["segments"]
    for segment in current:
        segment["preferred_video_id"] = None
        segment["preferred_scene_id"] = None
    split_segments = [
        {"id": "a", "start": 0, "end": 1, "preferred_video_id": "video_00", "preferred_scene_id": 5},
        {"id": "b", "start": 1, "end": 2, "preferred_video_id": "video_00", "preferred_scene_id": 5},
        {"id": "c", "start": 2, "end": 4},
        {"id": "d", "start": 4, "end": 6},
        {"id": "e", "start": 6, "end": 8},
    ]
    saved = client.put(url + "/cuts", json={"segments": split_segments})
    assert saved.status_code == 200, saved.text
    result = client.post(url + "/replan", json={"mode": "cuts"})
    assert result.status_code == 200, result.text
    clips = _read(directory / "work" / "edit_decision.json")["clips"]
    assert clips[0]["scene_id"] == clips[1]["scene_id"] == 5
    assert clips[0]["source_start"] != clips[1]["source_start"]
    assert (directory / "work" / "scenes.json").read_bytes() == original_scenes

    foreign = client.put(url + "/materials", json={"materials": [
        {"video_id": "video_99", "scene_id": 0, "start_time": 0, "end_time": 1, "status": "available"},
    ]})
    assert foreign.status_code == 404


def test_unified_edits_roll_back(env, media):
    client = env["client"]
    pid, _, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    cuts = client.get(url + "/cuts").json()
    work = directory / "work"
    before = {path.name: path.read_bytes() for path in work.glob("*.json")}
    revision = client.get(url).json()["revision"]

    failed = client.put(url + "/edits", json={
        "revision": revision,
        "beats": {"beat_times": [1.0, 2.0, 3.0]},
        "sections": {"sections": [{"start": 0, "end": 8, "label": "chorus"}]},
        "lyrics": {"lyrics": "invalid"},
    })
    assert failed.status_code in {400, 409}, failed.text
    after = {path.name: path.read_bytes() for path in work.glob("*.json")}
    assert after == before
    assert client.get(url).json()["revision"] == revision

    segments = deepcopy(cuts["segments"])
    segments[0]["note"] = "保留"
    saved = client.put(url + "/edits", json={
        "revision": revision,
        "cuts": {"segments": segments},
        "beats": {"beat_times": [1.0, 2.0, 3.0]},
        "sections": {"sections": [{"start": 0, "end": 8, "label": "chorus"}]},
        "lyrics": {"lyrics": [{"start": 0, "end": 1, "text": "新歌詞"}]},
        "marks": {"clips": [{"index": 1, "marks": ["keep"], "comment": "", "locked": True}]},
    })
    assert saved.status_code == 200, saved.text
    assert saved.json()["ok"] is True
    public = client.get(f"/api/jobs/{env['store'].directory(directory.name).name}/review").json()
    assert public["lyrics"][0]["text"] == "新歌詞"
    assert public["sections"][0]["label"] == "chorus"
    assert client.get(url + "/cuts").json()["segments"][1]["locked"] is True


def test_media_thumbnails_waveform_and_public_data(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    response = client.get(url + "/media/video_00", headers={"Range": "bytes=0-99"})
    assert response.status_code == 206
    assert response.content == media["video"][:100]
    assert response.headers["content-range"] == f"bytes 0-99/{len(media['video'])}"
    assert client.get(url + "/media/video_01").status_code == 404
    assert client.get(url + "/media/audio", headers={"Range": "bytes=0-9"}).status_code == 206

    thumb = client.get(url + "/materials/video_00/0/thumbnail")
    assert thumb.status_code == 200, thumb.text
    assert thumb.headers["content-type"] == "image/jpeg"
    assert thumb.content[:2] == b"\xff\xd8"
    assert list((directory / "work" / "thumbnails").glob("*.jpg"))
    assert client.get(url + "/materials/video_00/99/thumbnail").status_code == 404
    assert client.get(url + "/cover").status_code == 200

    wave = client.get(url + "/waveform")
    assert wave.status_code == 200, wave.text
    assert wave.json()["duration"] == 8.0
    assert wave.json()["peaks"]
    assert max(wave.json()["peaks"]) == 1.0
    assert min(wave.json()["peaks"]) >= 0.0

    env["store"].update(job_id, message=f"讀取 {directory}/input/video_00.mp4")
    for suffix in ("", "/cuts", "/materials", "/history"):
        text = client.get(url + suffix).text
        assert str(env["root"]) not in text
        assert "video_path" not in text
        assert "pipeline_snapshot" not in text

    completed = client.post(url + "/status", json={"status": "completed"})
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"


def test_analysis_pause_and_continue(env, media, monkeypatch):
    from auto_amv.pipeline import runner as runner_module

    client = env["client"]
    project = create(env)
    pid = project["id"]
    upload(env, pid, media)
    started = client.post(f"/api/projects/{pid}/start", json={"mode": "analyze"}).json()
    job_id = started["active_job_id"]
    directory = env["store"].directory(job_id)
    work = directory / "work"

    # Seed cached analysis so the real runner can stop at the analysis boundary.
    _json(work / "rhythm.json", {
        "bpm": 120, "duration": 8.0, "beat_interval": 0.5,
        "beat_times": [index * 0.5 for index in range(1, 16)],
        "sections": [{"start": 0, "end": 8, "label": "verse"}],
    })
    _json(work / "oped.json", [{"start": 0, "end": 12}])
    scenes = [
        {"id": i, "start_time": i * 2.0, "end_time": i * 2.0 + 2, "duration": 2.0}
        for i in range(6)
    ]
    _json(work / "scenes.json", [{
        "id": "video_00", "path": str(directory / "input" / "video_00.mp4"),
        "info": {"duration": 12.0, "fps": 10}, "scenes": scenes,
    }])
    rendered = []

    shown = []

    def fake_render(**kwargs):
        from auto_amv.pipeline import render_progress

        render_progress.plan(kwargs["work_dir"], {"clips": 1})
        render_progress.begin("clips", "剪切片段")
        shown.append(env["store"].get(job_id)["progress"])
        rendered.append(kwargs["plan"])
        Path(kwargs["output_path"]).write_bytes(media["video"])
        return Path(kwargs["output_path"])

    monkeypatch.setattr(runner_module, "render_edit", fake_render)
    monkeypatch.setattr(runner_module, "inspect_timeline", lambda *args, **kwargs: {})
    worker = JobWorker(env["settings"], env["store"])
    worker._run(job_id)
    paused = client.get(f"/api/projects/{pid}").json()
    assert paused["job"]["status"] == "succeeded", paused["job"]
    assert paused["analysis_only"] is True
    assert paused["has_materials"] is True
    assert paused["has_plan"] is False
    assert not rendered

    material = client.put(f"/api/projects/{pid}/materials", json={"materials": [
        {"video_id": "video_00", "scene_id": 0, "start_time": 0, "end_time": 2, "status": "excluded"},
    ]})
    assert material.status_code == 200, material.text
    saved_cuts = client.put(f"/api/projects/{pid}/cuts", json={"segments": [
        {"id": f"seg_{i + 1:03d}", "start": i * 2.0, "end": i * 2.0 + 2.0, "origin": "manual"}
        for i in range(4)
    ]})
    assert saved_cuts.status_code == 200, saved_cuts.text
    continued = client.post(f"/api/projects/{pid}/start", json={"mode": "continue"})
    assert continued.status_code == 200, continued.text
    assert continued.json()["active_job_id"] == job_id
    worker._run(job_id)
    finished = client.get(f"/api/projects/{pid}").json()
    assert finished["job"]["status"] == "succeeded", finished["job"]
    assert finished["has_film"] is True
    assert finished["has_plan"] is True
    assert finished["analysis_only"] is False
    assert rendered
    assert shown == [74]
    assert all(clip["scene_id"] != 0 for clip in rendered[0]["clips"])


def test_running_job_cancellation_and_render(env, media, monkeypatch):
    from auto_amv.core.cancellation import check_cancelled
    from auto_amv.pipeline.runner import PipelineRunner

    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    response = client.post(url + "/replan", json={"mode": "cuts", "render": True})
    assert response.status_code == 200, response.text
    assert response.json()["job"]["status"] == "queued"

    def fake_render(self, **kwargs):
        cancelled = client.post(url + "/cancel")
        assert cancelled.json()["job"]["cancel_requested"] is True
        check_cancelled()
        raise AssertionError("cancellation was ignored")

    monkeypatch.setattr(PipelineRunner, "render_existing", fake_render)
    JobWorker(env["settings"], env["store"])._run(job_id)
    project = client.get(url).json()
    assert project["job"]["cancelled"] is True
    assert project["job"]["status"] == "succeeded"
    assert project["has_film"] is True


def test_cors_and_separate_media_rate_limit(env, media, monkeypatch):
    pid, _, _ = analyzed(env, media)
    monkeypatch.setenv("AUTO_AMV_RATE_LIMIT_PER_MINUTE", "3")
    monkeypatch.setenv("AUTO_AMV_MEDIA_RATE_LIMIT_PER_MINUTE", "10")
    get_settings.cache_clear()
    client = TestClient(create_app())
    preflight = client.options(
        f"/api/projects/{pid}",
        headers={
            "Origin": "http://localhost:15173",
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert "PATCH" in preflight.headers["access-control-allow-methods"]
    assert "DELETE" in preflight.headers["access-control-allow-methods"]

    # CORS preflight may or may not consume the API bucket.
    codes = [client.get(f"/api/projects/{pid}").status_code for _ in range(4)]
    assert codes[-1] == 429
    media_codes = [
        client.get(f"/api/projects/{pid}/media/video_00", headers={"Range": "bytes=0-1"}).status_code
        for _ in range(11)
    ]
    assert media_codes[:10] == [206] * 10
    assert media_codes[-1] == 429
