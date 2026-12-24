import json
import time
from pathlib import Path

from auto_amv.core.settings import get_settings
from auto_amv.jobs.store import JobStore
from auto_amv.pipeline.mcp_tools import call_tool
from auto_amv.pipeline.edit_schema import EditSchemaError
from test_settings import _client


def _scene(scene_id: int, start: float, end: float) -> dict:
    return {
        "id": scene_id,
        "start_time": start,
        "end_time": end,
        "duration": end - start,
        "caption": f"鏡頭 {scene_id}",
        "shot_scale": "中景",
    }


def _write_job(client_tmp: Path) -> tuple[str, Path]:
    settings = get_settings()
    store = JobStore(settings.jobs_dir)
    record = store.create()
    job_id = record["id"]
    directory = store.directory(job_id)
    work = directory / "work"
    secret = "F:/secret/clip.mp4"
    rhythm = {
        "bpm": 120,
        "duration": 8.0,
        "beat_interval": 0.5,
        "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5],
        "onset_times": [2.5],
        "sections": [{"start": 0, "end": 8, "label": "verse"}],
    }
    scenes = [
        {
            "id": "video_00",
            "path": secret,
            "info": {"duration": 20.0},
            "scenes": [_scene(0, 0.0, 6.0), _scene(1, 6.0, 12.0), _scene(2, 12.0, 18.0), _scene(3, 18.0, 20.0)],
        }
    ]
    plan = {
        "audio_duration": 8.0,
        "bpm": 120,
        "clips": [
            {
                "index": 0,
                "timeline_start": 0.0,
                "timeline_end": 2.0,
                "video_id": "video_00",
                "video_path": secret,
                "scene_id": 0,
                "source_start": 0.0,
                "source_duration": 2.0,
                "transition": "cut",
                "section": "verse",
                "caption": "鏡頭 0",
                "lyric": "第一句",
            },
            {
                "index": 1,
                "timeline_start": 2.0,
                "timeline_end": 4.0,
                "video_id": "video_00",
                "video_path": secret,
                "scene_id": 1,
                "source_start": 6.0,
                "source_duration": 2.0,
                "transition": "cut",
                "section": "verse",
                "caption": "鏡頭 1",
                "lyric": "",
            },
            {
                "index": 2,
                "timeline_start": 4.0,
                "timeline_end": 8.0,
                "video_id": "video_00",
                "video_path": secret,
                "scene_id": 2,
                "source_start": 12.0,
                "source_duration": 4.0,
                "transition": "cut",
                "section": "verse",
                "caption": "鏡頭 2",
                "lyric": "",
            },
        ],
    }
    (work / "rhythm.json").write_text(json.dumps(rhythm), encoding="utf-8")
    (work / "scenes.json").write_text(json.dumps(scenes), encoding="utf-8")
    (work / "edit_decision.json").write_text(json.dumps(plan), encoding="utf-8")
    (work / "lyrics.json").write_text(json.dumps([{"start": 0.2, "end": 1.4, "text": "第一句"}]), encoding="utf-8")
    (directory / "input" / "song.wav").write_bytes(b"RIFF")
    export_directory = settings.exports_dir / job_id
    export_directory.mkdir(parents=True, exist_ok=True)
    (export_directory / "film.mp4").write_bytes(b"old-film")
    store.update(
        job_id,
        status="succeeded",
        progress=100,
        message="完成",
        inputs={
            "videos": ["video_00.mp4"],
            "audio": "song.wav",
            "lyrics": None,
            "beats_per_cut": 0,
            "style": "balanced",
            "use_character": True,
            "use_vocals": False,
        },
        result={"output": "film.mp4", "clip_count": 3, "duration": 8.0, "bpm": 120},
    )
    return job_id, directory


def test_review_payload_hides_paths_and_includes_beats(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, _directory = _write_job(tmp_path)
    response = client.get(f"/api/jobs/{job_id}/review")
    assert response.status_code == 200
    payload = response.json()
    dumped = json.dumps(payload)
    assert "F:/secret" not in dumped
    assert "video_path" not in dumped
    assert "api_key" not in dumped
    assert payload["beat_times"]
    assert payload["clips"][0]["source_start"] == 0.0
    assert payload["clips"][0]["transition"] == "cut"
    assert payload["lyrics"][0]["text"] == "第一句"


def test_review_marks_persist(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, directory = _write_job(tmp_path)
    saved = client.put(
        f"/api/jobs/{job_id}/review",
        json={"clips": [{"index": 1, "marks": ["replace"], "comment": "副歌角色不對", "locked": True}]},
    )
    assert saved.status_code == 200
    again = client.get(f"/api/jobs/{job_id}/review").json()
    clip = again["clips"][1]
    assert clip["marks"] == ["replace"]
    assert clip["comment"] == "副歌角色不對"
    assert clip["locked"] is True
    stored = json.loads((directory / "work" / "review.json").read_text(encoding="utf-8"))
    assert stored["clips"][0]["index"] == 1


def test_review_fills_missing_intro_beats(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, directory = _write_job(tmp_path)
    rhythm_path = directory / "work" / "rhythm.json"
    rhythm = json.loads(rhythm_path.read_text(encoding="utf-8"))
    rhythm["beat_times"] = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
    rhythm_path.write_text(json.dumps(rhythm), encoding="utf-8")
    payload = client.get(f"/api/jobs/{job_id}/review").json()
    assert any(abs(stamp - 1.0) < 0.08 for stamp in payload["beat_times"])
    response = client.post(
        f"/api/jobs/{job_id}/review/preview",
        json={"clips": [{"index": 0, "timeline_end": 1.1}]},
    )
    assert response.status_code == 200
    assert response.json()["clips"][0]["timeline_end"] == 1.0


def test_review_preview_snaps_cut_to_beat(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, _directory = _write_job(tmp_path)
    response = client.post(
        f"/api/jobs/{job_id}/review/preview",
        json={"clips": [{"index": 0, "timeline_end": 2.62}]},
    )
    assert response.status_code == 200
    clips = response.json()["clips"]
    assert clips[0]["timeline_end"] == 2.5
    assert clips[1]["timeline_start"] == 2.5
    assert clips[2]["timeline_end"] == 8.0


def test_review_preview_rejects_locked_clip(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, _directory = _write_job(tmp_path)
    locked = client.put(
        f"/api/jobs/{job_id}/review",
        json={"clips": [{"index": 0, "marks": ["keep"], "comment": "", "locked": True}]},
    )
    assert locked.status_code == 200
    response = client.post(
        f"/api/jobs/{job_id}/review/preview",
        json={"clips": [{"index": 0, "video_id": "video_00", "scene_id": 3}]},
    )
    assert response.status_code == 400
    assert "鎖定" in response.json()["detail"]


def test_review_blocks_running_job(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, _directory = _write_job(tmp_path)
    settings = get_settings()
    JobStore(settings.jobs_dir).update(job_id, status="running", message="處理中")
    response = client.get(f"/api/jobs/{job_id}/review")
    assert response.status_code == 409
    assert "處理中" in response.json()["detail"]


def test_review_requires_edit_plan(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    settings = get_settings()
    store = JobStore(settings.jobs_dir)
    record = store.create()
    store.update(record["id"], status="succeeded", message="完成")
    response = client.get(f"/api/jobs/{record['id']}/review")
    assert response.status_code == 409
    assert "剪輯表" in response.json()["detail"]


def test_failed_review_render_keeps_previous_film(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, directory = _write_job(tmp_path)
    queued = client.post(f"/api/jobs/{job_id}/review/render", json={"clips": []})
    assert queued.status_code == 200
    record = queued.json()
    for _ in range(80):
        record = client.get(f"/api/jobs/{job_id}").json()
        if record["status"] in {"succeeded", "failed"} and not (record.get("inputs") or {}).get("review_render"):
            break
        time.sleep(0.1)
    assert record["status"] == "succeeded"
    film = get_settings().exports_dir / job_id / "film.mp4"
    assert film.read_bytes() == b"old-film"
    plan = json.loads((directory / "work" / "edit_decision.json").read_text(encoding="utf-8"))
    assert plan["clips"][0]["timeline_end"] == 2.0
    assert (directory / "work" / "rhythm.json").exists()
    assert (directory / "work" / "scenes.json").exists()


def test_locked_clip_cannot_be_replaced_by_tool() -> None:
    plan = {
        "audio_duration": 4.0,
        "clips": [
            {
                "index": 0,
                "timeline_start": 0.0,
                "timeline_end": 4.0,
                "video_id": "video_00",
                "video_path": "job/input/video_00.mp4",
                "scene_id": 0,
                "source_start": 0.0,
                "source_duration": 4.0,
                "transition": "cut",
            }
        ],
    }
    videos = [
        {
            "id": "video_00",
            "path": "job/input/video_00.mp4",
            "info": {"duration": 8.0},
            "scenes": [_scene(0, 0.0, 4.0), _scene(1, 4.0, 8.0)],
        }
    ]
    try:
        call_tool(
            "replace_clip",
            {
                "plan": plan,
                "videos": videos,
                "index": 0,
                "video_id": "video_00",
                "scene_id": 1,
                "duration": 4.0,
                "config": {"review": {"locked": [0]}},
            },
        )
        raise AssertionError("locked clip should be rejected")
    except EditSchemaError as exc:
        assert "locked" in str(exc)


def test_candidates_omit_used_and_short_scenes(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    job_id, _directory = _write_job(tmp_path)
    response = client.get(f"/api/jobs/{job_id}/review/candidates", params={"index": 0})
    assert response.status_code == 200
    payload = response.json()
    dumped = json.dumps(payload)
    assert "F:/secret" not in dumped
    ids = {(item["video_id"], item["scene_id"]) for item in payload["candidates"]}
    assert ("video_00", 3) in ids
    assert ("video_00", 0) not in ids
    assert ("video_00", 1) not in ids
