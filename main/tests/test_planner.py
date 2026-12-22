from auto_amv.pipeline.planner import build_beat_segments, plan_edit


CONFIG = {
    "rhythm": {"beats_per_cut": 4},
    "editing": {"min_clip_length": 1.0, "max_clip_length": 4.0, "reuse_penalty": 0.35},
}


def test_build_beat_segments_covers_duration() -> None:
    rhythm = {"duration": 8.0, "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]}
    segments = build_beat_segments(rhythm, CONFIG)
    assert segments[0]["start"] == 0.0
    assert segments[-1]["end"] == 8.0
    assert all(item["end"] > item["start"] for item in segments)


def test_plan_edit_uses_available_scenes() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 7.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 3.0, "duration": 3.0},
                {"id": 1, "start_time": 3.0, "end_time": 7.0, "duration": 4.0},
            ],
        }
    ]
    rhythm = {"duration": 6.0, "bpm": 120, "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]}
    plan = plan_edit(videos, rhythm, CONFIG)
    assert plan["clip_count"] >= 1
    assert all(clip["video_id"] == "video_00" for clip in plan["clips"])
    covered = sum(clip["source_duration"] for clip in plan["clips"])
    assert covered >= 5.5
