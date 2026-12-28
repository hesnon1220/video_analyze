from auto_amv.api import review
from auto_amv.pipeline.edit_schema import validate_edit
from test_projects import _json, _read, analyzed, env, media  # noqa: F401


def setup_short_scene(env, media):
    pid, job_id, directory = analyzed(env, media)
    work = directory / "work"
    videos = _read(work / "scenes.json")
    # Scene 4 is long enough to provide dissolve handles.
    videos[0]["info"]["duration"] = 16.0
    videos[0]["scenes"][4].update(start_time=8.0, end_time=12.0, duration=4.0)
    videos[0]["scenes"] = videos[0]["scenes"][:5]
    # Leave only 1.7 seconds in the first two scenes, too little for dissolve handles.
    for index in (0, 1):
        videos[0]["scenes"][index].update(end_time=index * 2.0 + 1.7, duration=1.7)
    plan = _read(work / "edit_decision.json")
    for index in (0, 1):
        plan["clips"][index].update(source_duration=1.7, playback_rate=0.85)
    _json(work / "edit_decision.json", plan)
    _json(work / "scenes.json", videos)
    return pid, job_id, directory


def test_save_insufficient_transition_and_resolve_on_render(env, media):
    client = env["client"]
    pid, job_id, directory = setup_short_scene(env, media)
    url = f"/api/projects/{pid}"
    work = directory / "work"

    saved = client.put(url + "/edits", json={"clips": [{"index": 1, "transition": "dissolve"}]})
    assert saved.status_code == 200, saved.text
    draft = _read(work / "edit_decision.json")
    assert draft["draft_pending"] is True
    assert draft["clips"][1]["transition"] == "dissolve"
    assert draft["clips"][1]["scene_id"] == 1
    assert client.get(url).json()["render_pending"] is True

    # Only one long scene exists, but both sides need handles.
    # The platform keeps a renderable cut instead of stopping for a manual fix.
    from auto_amv.pipeline import composer

    rendered = client.post(url + "/render", json={"apply_pending": True})
    assert rendered.status_code == 200, rendered.text
    plan = _read(work / "edit_decision.json")
    assert not plan.get("draft_pending")
    validate_edit(plan, review.load_videos(directory), 8.0)
    for index in range(1, len(plan["clips"])):
        if plan["clips"][index]["transition"] != "dissolve":
            continue
        tail, head = composer._dissolve_handles(plan["clips"], index, 10, 3.0, 0.5)
        assert tail > 0 and head > 0
    env["store"].update(job_id, status="succeeded", progress=100, error=None)

    videos = _read(work / "scenes.json")
    videos[0]["scenes"].append(
        {"id": 5, "start_time": 12.0, "end_time": 16.0, "duration": 4.0, "caption": "長鏡頭"}
    )
    _json(work / "scenes.json", videos)
    saved = client.put(url + "/edits", json={"clips": [{"index": 1, "transition": "dissolve"}]})
    assert saved.status_code == 200, saved.text
    rendered = client.post(url + "/render", json={"apply_pending": True})
    assert rendered.status_code == 200, rendered.text
    plan = _read(work / "edit_decision.json")
    assert not plan.get("draft_pending")
    assert plan["clips"][1]["transition"] == "dissolve"
    assert {plan["clips"][0]["scene_id"], plan["clips"][1]["scene_id"]} == {4, 5}
    assert [plan["clips"][i]["scene_id"] for i in (2, 3)] == [2, 3]
    validate_edit(plan, review.load_videos(directory), 8.0)
    assert plan["clips"][0]["window_end"] - (
        plan["clips"][0]["source_start"] + plan["clips"][0]["source_duration"]
    ) >= 0.248
    assert plan["clips"][1]["source_start"] - plan["clips"][1]["window_start"] >= 0.248


def test_save_duplicate_and_short_source_then_replan(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    work = directory / "work"

    preview = client.post(
        f"/api/jobs/{job_id}/review/preview",
        json={"clips": [{"index": 1, "video_id": "video_00", "scene_id": 0}]},
    )
    assert preview.status_code == 200, preview.text

    saved = client.put(
        url + "/edits",
        json={
            "clips": [
                {"index": 1, "video_id": "video_00", "scene_id": 0},
                {"index": 2, "source_start": 4.0, "source_duration": 0.5},
                {"index": 3, "transition": "flash"},
            ]
        },
    )
    assert saved.status_code == 200, saved.text
    draft = _read(work / "edit_decision.json")
    assert draft["clips"][1]["scene_id"] == 0
    assert draft["clips"][2]["source_duration"] == 0.5

    cuts = client.get(url + "/cuts").json()["segments"]
    cuts[3]["preferred_video_id"] = "video_00"
    cuts[3]["preferred_scene_id"] = 5
    assert client.put(url + "/cuts", json={"segments": cuts}).status_code == 200

    rendered = client.post(url + "/render", json={"apply_pending": True})
    assert rendered.status_code == 200, rendered.text
    plan = _read(work / "edit_decision.json")
    validate_edit(plan, review.load_videos(directory), 8.0)
    assert plan["clips"][3]["scene_id"] == 5
    assert plan["clips"][3]["transition"] == "flash"


def test_locked_conflict_identifies_segment(env, media):
    client = env["client"]
    pid, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    cuts = client.get(url + "/cuts").json()["segments"]
    cuts[1]["locked"] = True
    assert client.put(url + "/cuts", json={"segments": cuts}).status_code == 200
    saved = client.put(url + "/edits", json={"clips": [{"index": 1, "transition": "dissolve"}]})
    assert saved.status_code == 200, saved.text
    rendered = client.post(url + "/render", json={"apply_pending": True})
    assert rendered.status_code == 200, rendered.text
    plan = _read(directory / "work" / "edit_decision.json")
    assert plan["clips"][1]["scene_id"] == 1
    assert plan["clips"][1]["transition"] == "cut"
    env["store"].update(job_id, status="succeeded", progress=100, error=None)

    locked = client.put(url + "/edits", json={"clips": [{"index": 1, "source_start": 2.1}]})
    assert locked.status_code == 409
    assert "第 2 段" in str(locked.json()["detail"])

    plan = review.load_plan(directory)
    try:
        review.apply_review_edits(
            plan,
            review.load_videos(directory),
            review.load_rhythm(directory),
            {"clips": [{"index": 2, "source_start": 4.0, "source_duration": 0.5}]},
        )
    except review.ReviewError as exc:
        assert "第 3 段" in str(exc)
        assert exc.conflicts
    else:
        raise AssertionError("strict validation should identify the failing clip")


def test_render_repairs_untouched_crossfades_and_preserves_adjacent_ones(env, media):
    from auto_amv.pipeline import composer

    client = env["client"]
    pid, _, directory = analyzed(env, media)
    work = directory / "work"
    videos = _read(work / "scenes.json")
    videos[0]["info"]["duration"] = 24.0
    for index, scene in enumerate(videos[0]["scenes"]):
        scene.update(start_time=index * 4.0, end_time=index * 4.0 + 4.0, duration=4.0)
    _json(work / "scenes.json", videos)

    plan = _read(work / "edit_decision.json")
    for index, clip in enumerate(plan["clips"]):
        clip.update(
            source_start=index * 4.0 + 1.0,
            source_duration=2.0,
            window_start=index * 4.0,
            window_end=index * 4.0 + 4.0,
            transition="dissolve" if index in (1, 2) else "cut",
        )
    # The middle clip has footage for its incoming crossfade, but ends at the
    # scene boundary, so the following automatic crossfade would become a cut.
    plan["clips"][1]["source_start"] = 6.0
    # The first clip has only a short handle, but its crossfade still renders.
    plan["clips"][0]["source_start"] = 1.85
    _json(work / "edit_decision.json", plan)
    assert composer._dissolve_handles(plan["clips"], 1, 30, 3.0, 0.5) != (0, 0)
    assert composer._dissolve_handles(plan["clips"], 2, 30, 3.0, 0.5) == (0, 0)

    response = client.post(f"/api/projects/{pid}/render", json={"apply_pending": True})
    assert response.status_code == 200, response.text
    result = _read(work / "edit_decision.json")["clips"]
    assert [clip["transition"] for clip in result] == ["cut", "dissolve", "dissolve", "cut"]
    for index in (1, 2):
        tail, head = composer._dissolve_handles(result, index, 30, 3.0, 0.5)
        assert tail > 0 and head > 0
    assert result[0]["source_start"] == 1.85
    assert result[3]["source_start"] == 13.0
    assert [clip["scene_id"] for clip in result] == [0, 1, 2, 3]


def test_render_repairs_dissolve_when_scene_split_removes_handles(env, media):
    from auto_amv.pipeline import composer

    client = env["client"]
    pid, _, directory = analyzed(env, media)
    url = f"/api/projects/{pid}"
    work = directory / "work"
    videos = _read(work / "scenes.json")
    videos[0]["info"]["duration"] = 20.0
    for index, scene in enumerate(videos[0]["scenes"]):
        scene.update(start_time=index * 3.0, end_time=index * 3.0 + 3.0, duration=3.0)
    videos[0]["scenes"][1]["detected_parts"] = [
        {"start_time": 3.0, "end_time": 4.2},
        {"start_time": 4.7, "end_time": 6.0},
    ]
    videos[0]["scenes"][4].update(start_time=12.0, end_time=18.0, duration=6.0)
    _json(work / "scenes.json", videos)

    plan = _read(work / "edit_decision.json")
    plan["clips"][0].update(
        source_start=0.4,
        source_duration=2.0,
        window_start=0.0,
        window_end=3.0,
        transition="cut",
    )
    plan["clips"][1].update(
        source_start=3.4,
        source_duration=2.0,
        playback_rate=1.0,
        window_start=3.0,
        window_end=6.0,
        transition="dissolve",
    )
    plan["draft_pending"] = True
    _json(work / "edit_decision.json", plan)

    rendered = client.post(url + "/render", json={"apply_pending": True})
    assert rendered.status_code == 200, rendered.text
    result = _read(work / "edit_decision.json")
    clip = result["clips"][1]
    start = float(clip["source_start"])
    end = start + float(clip["source_duration"])
    parts = review.load_videos(directory)[0]["scenes"][clip["scene_id"]]
    ranges = parts.get("material_parts") or [{"start_time": parts["start_time"], "end_time": parts["end_time"]}]
    assert any(part["start_time"] - 0.002 <= start and end <= part["end_time"] + 0.002 for part in ranges)
    if clip["transition"] == "dissolve":
        tail, head = composer._dissolve_handles(result["clips"], 1, 10, 3.0, 0.5)
        assert tail > 0 and head > 0
    validate_edit(result, review.load_videos(directory), 8.0)
