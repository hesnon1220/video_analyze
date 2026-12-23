from auto_amv.pipeline.edit_schema import EditSchemaError
from auto_amv.pipeline.llm_agent import run_cut_agent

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
    "runtime": {
        "llm_api_key": "test-key",
        "llm_base_url": "https://api.openai.com/v1",
        "llm_model": "gpt-4o-mini",
        "llm_max_tool_steps": 4,
    },
}


def test_llm_agent_uses_mcp_tools() -> None:
    calls = {"count": 0}

    def fake_chat(**_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {"name": "propose_edit", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            }
        if calls["count"] == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "function": {"name": "score_edit", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": "ready"}}]}

    plan = run_cut_agent(videos=VIDEOS, rhythm=RHYTHM, lyrics=[], config=CONFIG, chat=fake_chat)
    assert plan["director_source"] == "llm_mcp"
    assert plan["clip_count"] >= 1
    assert plan["clips"][0]["video_path"] == "job/input/video_00.mp4"
    assert all("path" not in str(item) or item.get("ok") for item in plan["agent_trace"])


def test_llm_agent_rejects_path_arguments() -> None:
    def fake_chat(**_kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "function": {
                                    "name": "propose_edit",
                                    "arguments": '{"video_path": "C:/Windows/secret.mp4"}',
                                },
                            }
                        ]
                    }
                }
            ]
        }

    try:
        run_cut_agent(videos=VIDEOS, rhythm=RHYTHM, lyrics=[], config=CONFIG, chat=fake_chat)
        assert False, "expected missing plan"
    except EditSchemaError as exc:
        assert "did not propose" in str(exc)
