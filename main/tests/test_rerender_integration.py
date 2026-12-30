import json

import cv2
import numpy as np
import pytest

from auto_amv.api import review
from auto_amv.core.runtime_config import save_overlay
from auto_amv.jobs.worker import JobWorker
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline import runner as runner_module
from auto_amv.pipeline.edit_schema import EditSchemaError, validate_edit
from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.scene_detector import SCENE_DETECTION_VERSION
from auto_amv.pipeline.scene_refresh import refresh_used_scenes
from test_projects import _json, _read, analyzed, env, media  # noqa: F401


def prepare(env, media, monkeypatch):
    pid, job_id, directory = analyzed(env, media)
    work = directory / "work"
    videos = _read(work / "scenes.json")
    for scene in videos[0]["scenes"]:
        scene["detection_version"] = SCENE_DETECTION_VERSION
    _json(work / "scenes.json", videos)
    rendered = []

    def fake_render(**kwargs):
        rendered.append(kwargs["plan"])
        kwargs["output_path"].write_bytes(media["video"])
        return kwargs["output_path"]

    monkeypatch.setattr(runner_module, "render_edit", fake_render)
    monkeypatch.setattr(runner_module, "inspect_timeline", lambda *args, **kwargs: {})
    return pid, job_id, directory, rendered


def marks(directory, job_id):
    return review.load_review_marks(directory, job_id)["clips"]


def queue(env, pid, job_id, payload=None):
    response = env["client"].post(f"/api/projects/{pid}/render", json=payload or {})
    assert response.status_code == 200, response.text
    JobWorker(env["settings"], env["store"])._run(job_id)


def test_render_endpoint_replaces_marked_clip_after_failed_attempt(env, media, monkeypatch):
    pid, job_id, directory, rendered = prepare(env, media, monkeypatch)
    work = directory / "work"
    saved = env["client"].put(
        f"/api/projects/{pid}/edits",
        json={"marks": [
            {"index": 0, "marks": [], "locked": True},
            {"index": 1, "marks": ["replace"], "locked": False},
        ]},
    )
    assert saved.status_code == 200, saved.text
    before = _read(work / "edit_decision.json")
    successful = runner_module.render_edit

    def fail(**kwargs):
        raise RuntimeError("render failed")

    monkeypatch.setattr(runner_module, "render_edit", fail)
    queue(env, pid, job_id)
    assert any("replace" in item["marks"] for item in marks(directory, job_id))

    monkeypatch.setattr(runner_module, "render_edit", successful)
    queue(env, pid, job_id)
    job = env["store"].get(job_id)
    assert job["status"] == "succeeded", job
    assert not job.get("error"), job
    after = rendered[-1]
    assert after["clips"][1]["scene_id"] != before["clips"][1]["scene_id"]
    assert after["clips"][0]["scene_id"] == before["clips"][0]["scene_id"]
    assert not any("replace" in item["marks"] for item in marks(directory, job_id))


@pytest.mark.parametrize("mode", ["cuts", "materials"])
def test_replanning_replaces_marked_clip_and_retains_mark_until_render(env, media, monkeypatch, mode):
    _, job_id, directory, _ = prepare(env, media, monkeypatch)
    cuts = edit.get_cuts(directory)
    review.save_review_marks(
        directory, job_id,
        {"clips": [{"index": 2, "marks": ["replace"], "locked": False}]},
        4,
    )
    plan = edit.plan_fixed(directory, cuts, {}, mode=mode)
    assert plan["clips"][2]["scene_id"] != 2
    edit.commit_plan(directory, job_id, cuts, plan)
    assert "replace" in marks(directory, job_id)[0]["marks"]


def test_worker_llm_uses_saved_settings_and_preserves_manual_edits(env, media, monkeypatch):
    pid, job_id, directory, rendered = prepare(env, media, monkeypatch)
    work = directory / "work"
    save_overlay(env["settings"], {"llm": {
        "api_key": "test-key",
        "base_url": "https://llm.example.invalid/v1",
        "model": "test-model",
        "director_mode": "llm_mcp",
    }})
    videos = _read(work / "scenes.json")
    videos[0]["info"]["duration"] = 30
    for index in range(6, 10):
        videos[0]["scenes"].append({
            "id": index,
            "start_time": 12.0 + (index - 6) * 4,
            "end_time": 16.0 + (index - 6) * 4,
            "duration": 4.0,
            "detection_version": SCENE_DETECTION_VERSION,
        })
    _json(work / "scenes.json", videos)
    response = env["client"].put(
        f"/api/projects/{pid}/edits",
        json={
            "clips": [
                {"index": 0, "video_id": "video_00", "scene_id": 4},
                {"index": 1, "source_start": 2.1, "source_duration": 1.9},
                {"index": 3, "transition": "flash"},
            ],
            "marks": [{"index": 2, "marks": [], "locked": True}],
        },
    )
    assert response.status_code == 200, response.text
    cuts = env["client"].get(f"/api/projects/{pid}/cuts").json()["segments"]
    before = _read(work / "edit_decision.json")
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        payload = json.loads(kwargs["messages"][1]["content"].split("\n", 1)[1])
        indexes = [item["index"] for item in payload["clips"]]
        assert indexes == [3]
        candidate = payload["clips"][0]["candidates"][0]
        changes = [
            {"index": 3, "video_id": candidate["video_id"], "scene_id": candidate["scene_id"], "transition": "cut"},
            {"index": 0, "video_id": "video_00", "scene_id": 5},
        ]
        return {"choices": [{"message": {"content": json.dumps({"changes": changes})}}]}

    monkeypatch.setattr("auto_amv.pipeline.llm_client.chat_completion", fake)
    queue(env, pid, job_id)
    job = env["store"].get(job_id)
    assert not job.get("error"), job
    assert len(calls) == 1
    assert calls[0]["api_key"] == "test-key"
    assert calls[0]["base_url"] == "https://llm.example.invalid/v1"
    assert calls[0]["model"] == "test-model"
    after = rendered[-1]
    for index in range(3):
        for field in ("video_id", "scene_id"):
            assert after["clips"][index][field] == before["clips"][index][field]
        for field in ("source_start", "source_duration"):
            assert after["clips"][index][field] == pytest.approx(before["clips"][index][field])
    assert after["clips"][3]["scene_id"] != before["clips"][3]["scene_id"]
    assert after["clips"][3]["transition"] == "flash"
    assert [(c["timeline_start"], c["timeline_end"]) for c in after["clips"]] == [
        (s["start"], s["end"]) for s in cuts
    ]

    # Manual source choices remain protected on subsequent renders.
    calls.clear()
    queue(env, pid, job_id)
    assert len(calls) == 1


def test_rerender_shows_progress_while_composing(env, media, monkeypatch):
    from auto_amv.pipeline import render_progress

    pid, job_id, _, _ = prepare(env, media, monkeypatch)
    successful = runner_module.render_edit
    seen = []

    def watched(**kwargs):
        render_progress.plan(kwargs["work_dir"], {"a": 1, "b": 1})
        render_progress.begin("a", "剪切片段")
        seen.append(env["store"].get(job_id))
        render_progress.begin("b", "編碼成片")
        seen.append(env["store"].get(job_id))
        return successful(**kwargs)

    monkeypatch.setattr(runner_module, "render_edit", watched)
    queue(env, pid, job_id)
    assert [(job["progress"], job["message"]) for job in seen] == [(10, "剪切片段"), (50, "編碼成片")]
    assert seen[0]["inputs"]["review_render"] is True
    done = env["client"].get(f"/api/projects/{pid}").json()["job"]
    assert done["progress"] == 100 and done["render_only"] is True


def test_disabled_llm_is_not_called_on_rerender(env, media, monkeypatch):
    pid, job_id, _, rendered = prepare(env, media, monkeypatch)
    save_overlay(env["settings"], {"llm": {"api_key": "test-key", "director_mode": "rules"}})

    def unexpected(**kwargs):
        raise AssertionError("LLM should be disabled")

    monkeypatch.setattr("auto_amv.pipeline.llm_client.chat_completion", unexpected)
    queue(env, pid, job_id)
    assert rendered
    assert not env["store"].get(job_id).get("error")


def test_cached_scene_is_split_on_rerender(env, media, monkeypatch):
    pid, job_id, directory, rendered = prepare(env, media, monkeypatch)
    work = directory / "work"
    videos = _read(work / "scenes.json")
    path = directory / "input" / "cached.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (160, 90))
    assert writer.isOpened()
    for index in range(144):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[:] = (40, 60, 180) if index < 60 else (180, 150, 40)
        writer.write(frame)
    writer.release()

    videos = [{
        "id": "video_00",
        "path": str(path),
        "info": {"duration": 12.0, "fps": 12.0},
        "scenes": [
            {"id": 0, "start_time": 0.0, "end_time": 10.0, "duration": 10.0},
            {"id": 1, "start_time": 10.0, "end_time": 12.0, "duration": 2.0,
             "detection_version": SCENE_DETECTION_VERSION},
        ],
    }]
    _json(work / "scenes.json", videos)
    clip = {
        "index": 0, "timeline_start": 0.0, "timeline_end": 3.0,
        "video_id": "video_00", "video_path": str(path), "scene_id": 0,
        "source_start": 3.5, "source_duration": 3.0, "transition": "cut",
        "window_start": 0.0, "window_end": 10.0,
    }
    _json(work / "edit_decision.json", {"audio_duration": 3.0, "clips": [clip]})
    rhythm = _read(work / "rhythm.json")
    rhythm["duration"] = 3.0
    _json(work / "rhythm.json", rhythm)
    (work / "cut_segments.json").unlink(missing_ok=True)

    assert refresh_used_scenes(directory, {"scene_detection": {"tail_trim_sec": 0.5}})
    refreshed = _read(work / "scenes.json")
    scene = refreshed[0]["scenes"][0]
    assert scene["id"] == 0
    parts = scene["detected_parts"]
    assert len(parts) == 2
    assert parts[0]["end_time"] <= 4.55
    assert parts[1]["start_time"] >= 4.95
    with pytest.raises(EditSchemaError):
        validate_edit({"clips": [clip]}, review.load_videos(directory), 3.0)

    from auto_amv.pipeline.draft_edit import save_resolved

    save_resolved(directory, {})
    fixed = _read(work / "edit_decision.json")["clips"][0]
    start = fixed["source_start"]
    end = start + fixed["source_duration"]
    assert any(p["start_time"] - 0.002 <= start and end <= p["end_time"] + 0.002 for p in parts)
    assert not refresh_used_scenes(directory, {})


def test_initial_planning_stays_within_scene_parts():
    videos = [{
        "id": "video_00",
        "path": "missing.mp4",
        "info": {"duration": 12.0},
        "content_window": {"start": 0.0, "end": 12.0},
        "scenes": [{
            "id": 0, "start_time": 0.0, "end_time": 12.0, "duration": 12.0,
            "material_parts": [
                {"start_time": 0.0, "end_time": 4.5},
                {"start_time": 5.0, "end_time": 12.0},
            ],
        }],
    }]
    rhythm = {"duration": 6.0, "bpm": 120, "beat_times": [], "sections": []}
    config = {"editing": {"hold_min_sec": 6.0, "hold_target_sec": 6.0, "hold_max_sec": 6.0}}
    plan = validate_edit(plan_edit(videos, rhythm, config), videos, 6.0)
    for clip in plan["clips"]:
        assert clip["source_start"] >= 5.0
        assert clip["source_start"] + clip["source_duration"] <= 12.0
        assert clip["window_start"] >= 5.0
        assert clip["window_end"] <= 12.0
