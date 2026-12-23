from auto_amv.pipeline.director import direct_edit
from auto_amv.pipeline.edit_schema import EditSchemaError, validate_edit
from auto_amv.pipeline.mcp_tools import call_tool, list_tools
from auto_amv.pipeline.planner import plan_edit


VIDEOS = [
    {
        "id": "video_00",
        "path": "job/input/video_00.mp4",
        "info": {"duration": 16.0},
        "scenes": [
            {
                "id": 0,
                "start_time": 0.0,
                "end_time": 4.0,
                "duration": 4.0,
                "visual_score": 0.6,
                "caption": "中景，平穩，動作小",
            },
            {
                "id": 1,
                "start_time": 4.0,
                "end_time": 8.0,
                "duration": 4.0,
                "visual_score": 0.7,
                "caption": "近景，平穩，動作小",
            },
            {
                "id": 2,
                "start_time": 8.0,
                "end_time": 12.0,
                "duration": 4.0,
                "visual_score": 0.65,
                "caption": "遠景，平穩，動作小",
            },
            {
                "id": 3,
                "start_time": 12.0,
                "end_time": 16.0,
                "duration": 4.0,
                "visual_score": 0.62,
                "caption": "中景，平穩，動作小",
            },
        ],
    }
]
RHYTHM = {"duration": 4.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0]}
CONFIG = {
    "rhythm": {"beats_per_cut": 4},
    "editing": {"min_clip_length": 1.0, "max_clip_length": 4.0, "reuse_penalty": 0.35},
    "runtime": {},
}


def test_validate_edit_accepts_rule_plan() -> None:
    plan = plan_edit(VIDEOS, RHYTHM, CONFIG)
    validated = validate_edit(plan, VIDEOS, 4.0)
    assert validated["clip_count"] >= 1
    assert validated["clips"][0]["video_path"] == "job/input/video_00.mp4"


def test_validate_edit_rejects_foreign_path() -> None:
    plan = plan_edit(VIDEOS, RHYTHM, CONFIG)
    plan["clips"][0]["video_path"] = "C:/Windows/secret.mp4"
    try:
        validate_edit(plan, VIDEOS, 4.0)
        assert False, "expected schema error"
    except EditSchemaError as exc:
        assert "outside" in str(exc)


def test_validate_edit_rejects_reused_scene() -> None:
    plan = plan_edit(VIDEOS, RHYTHM, CONFIG)
    if len(plan["clips"]) < 2:
        plan["clips"].append(dict(plan["clips"][0], index=1, timeline_start=2.0, timeline_end=4.0))
        plan["clip_count"] = len(plan["clips"])
    else:
        plan["clips"][1]["scene_id"] = plan["clips"][0]["scene_id"]
        plan["clips"][1]["source_start"] = plan["clips"][0]["source_start"]
    try:
        validate_edit(plan, VIDEOS, 4.0)
        assert False, "expected reused scene error"
    except EditSchemaError as exc:
        assert "reuses" in str(exc)


def test_validate_edit_rejects_source_past_scene_end() -> None:
    plan = plan_edit(VIDEOS, RHYTHM, CONFIG)
    plan["clips"][0]["source_duration"] = 4.4
    try:
        validate_edit(plan, VIDEOS, 4.0)
        assert False, "expected scene overflow error"
    except EditSchemaError as exc:
        assert "outside" in str(exc)


def test_director_falls_back_to_rules_without_key() -> None:
    plan = direct_edit(VIDEOS, RHYTHM, CONFIG)
    assert plan["director_source"] == "rules"
    assert plan["clips"][0]["transition"] == "fade"


def test_mcp_tools_are_whitelisted() -> None:
    assert "propose_edit" in list_tools()
    assert "inspect_timeline" in list_tools()
    assert "score_edit" in list_tools()
    assert "refine_edit" in list_tools()
    assert "replace_clip" in list_tools()
    assert "drop_spikes" in list_tools()
    plan = call_tool(
        "propose_edit",
        {"videos": VIDEOS, "rhythm": RHYTHM, "config": CONFIG, "lyrics": []},
    )
    updated = call_tool(
        "set_transition",
        {"plan": plan, "videos": VIDEOS, "duration": 4.0, "index": 0, "transition": "fade"},
    )
    assert updated["clips"][0]["transition"] == "fade"
    try:
        call_tool("run_shell", {})
        assert False, "expected unknown tool"
    except EditSchemaError:
        pass
