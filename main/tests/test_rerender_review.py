import json

import pytest

from auto_amv.api import review
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline.lyrics import write_ass
from auto_amv.pipeline.rerender_edit import finish_rerender, prepare_rerender
from test_projects import _json, _read, analyzed, env, media  # noqa: F401


def setup(env, media):
    pid, job_id, directory = analyzed(env, media)
    work = directory / "work"
    plan = _read(work / "edit_decision.json")
    videos = _read(work / "scenes.json")
    used = {int(clip["scene_id"]) for clip in plan["clips"]}
    next_id = max(int(scene["id"]) for scene in videos[0]["scenes"]) + 1
    videos[0]["info"]["duration"] = 40.0
    for offset in range(2):
        start = 20.0 + offset * 5.0
        videos[0]["scenes"].append(
            {"id": next_id + offset, "start_time": start, "end_time": start + 4.5, "duration": 4.5, "caption": "新鏡頭"}
        )
    _json(work / "scenes.json", videos)
    return pid, job_id, directory, plan, [next_id, next_id + 1]


def mark(directory, job_id, index, locked=False):
    plan = _read(directory / "work" / "edit_decision.json")
    review.save_review_marks(
        directory,
        job_id,
        {"clips": [{"index": index, "marks": ["replace"], "comment": "", "locked": locked}]},
        len(plan["clips"]),
    )


def test_marked_clip_is_replaced_and_mark_clears_after_render(env, media):
    _, job_id, directory, before, _ = setup(env, media)
    mark(directory, job_id, 1)
    after = prepare_rerender(directory, {"render": {}, "runtime": {}})
    assert after["clips"][1]["scene_id"] != before["clips"][1]["scene_id"]
    assert after["clips"][1]["transition"] == before["clips"][1].get("transition", "cut")
    for index in (0, 2, 3):
        assert after["clips"][index]["scene_id"] == before["clips"][index]["scene_id"]
    assert "replace" in review.load_review_marks(directory, job_id)["clips"][0]["marks"]

    # A retry after a failed render keeps the replacement already selected.
    retried = prepare_rerender(directory, {"render": {}, "runtime": {}})
    assert retried["clips"][1]["scene_id"] == after["clips"][1]["scene_id"]

    finish_rerender(directory, job_id)
    assert review.load_review_marks(directory, job_id)["clips"] == []


def test_locked_marked_clip_reports_location(env, media):
    _, job_id, directory, _, _ = setup(env, media)
    mark(directory, job_id, 1, locked=True)
    with pytest.raises(edit.EditConflict, match="第 2 段"):
        prepare_rerender(directory, {"render": {}, "runtime": {}})


def test_rerender_uses_llm_and_preserves_locked_clips(env, media, monkeypatch):
    _, job_id, directory, before, available = setup(env, media)
    mark(directory, job_id, 1)
    plan = _read(directory / "work" / "edit_decision.json")
    plan["clips"][0]["locked"] = True
    _json(directory / "work" / "edit_decision.json", plan)
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        payload = json.loads(kwargs["messages"][1]["content"].split("\n", 1)[1])
        assert all(item["index"] != 0 for item in payload["clips"])
        changes = [
            {"index": 1, "video_id": "video_00", "scene_id": available[1]},
            {"index": 0, "video_id": "video_00", "scene_id": available[0]},
        ]
        return {"choices": [{"message": {"content": json.dumps({"changes": changes})}}]}

    monkeypatch.setattr("auto_amv.pipeline.llm_client.chat_completion", fake)
    config = {"render": {}, "runtime": {"llm_api_key": "test", "llm_director": "llm_mcp", "llm_model": "test"}}
    after = prepare_rerender(directory, config)
    assert calls
    assert after["clips"][1]["scene_id"] == available[1]
    assert after["clips"][0]["scene_id"] == before["clips"][0]["scene_id"]
    assert after["director_source"] == "llm"


def test_rerender_falls_back_when_llm_fails(env, media, monkeypatch):
    _, job_id, directory, before, _ = setup(env, media)
    mark(directory, job_id, 1)

    def fail(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr("auto_amv.pipeline.llm_client.chat_completion", fail)
    config = {"render": {}, "runtime": {"llm_api_key": "test", "llm_director": "llm_mcp"}}
    after = prepare_rerender(directory, config)
    assert after["clips"][1]["scene_id"] != before["clips"][1]["scene_id"]


def test_lyric_position_is_saved_and_rendered(env, media, tmp_path):
    pid, job_id, directory = analyzed(env, media)
    work = directory / "work"
    line = {"start": 1.0, "end": 2.0, "text": "歌詞", "x": 0.3, "y": 0.2}
    _json(work / "lyrics.json", [{"start": 1.0, "end": 2.0, "text": "歌詞"}])
    response = env["client"].put(f"/api/projects/{pid}/edits", json={"lyrics": {"lyrics": [line]}})
    assert response.status_code == 200, response.text
    loaded = review.load_public_review(directory, job_id)["lyrics"][0]
    assert (loaded["x"], loaded["y"]) == (0.3, 0.2)
    ass = write_ass(review.load_lyrics(directory), tmp_path / "lyrics.ass", 1280, 720, "Arial")
    assert "{\\an5\\pos(384,144)}歌詞" in ass.read_text(encoding="utf-8")

    reset = {"start": 1.0, "end": 2.0, "text": "歌詞"}
    response = env["client"].put(f"/api/projects/{pid}/edits", json={"lyrics": {"lyrics": [reset]}})
    assert response.status_code == 200, response.text
    assert "x" not in review.load_public_review(directory, job_id)["lyrics"][0]
