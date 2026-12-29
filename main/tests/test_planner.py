from auto_amv.pipeline.planner import build_beat_segments, plan_edit


CONFIG = {
    "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 8.0,
            "hold_min_sec": 3.0,
            "hold_target_sec": 4.0,
            "hold_max_sec": 5.0,
            "reuse_penalty": 0.35,
            "allow_reuse": False,
        },
}


def _scenes(count: int, duration: float = 3.0) -> list[dict]:
    scenes = []
    cursor = 0.0
    for index in range(count):
        scenes.append(
            {
                "id": index,
                "start_time": cursor,
                "end_time": cursor + duration,
                "duration": duration,
                "visual_score": 0.5,
            }
        )
        cursor += duration
    return scenes


def test_build_beat_segments_covers_duration() -> None:
    rhythm = {"duration": 8.0, "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]}
    segments = build_beat_segments(rhythm, CONFIG)
    assert segments[0]["start"] == 0.0
    assert segments[-1]["end"] == 8.0
    assert all(item["end"] > item["start"] for item in segments)


def test_high_energy_creates_denser_cuts() -> None:
    beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
    quiet = {
        "duration": 8.0,
        "beat_times": beats,
        "energy_curve": [{"time": item, "value": 0.1} for item in beats],
    }
    loud_curve = []
    for item in beats:
        loud_curve.append({"time": item - 0.25, "value": 0.05})
        loud_curve.append({"time": item, "value": 0.95})
    loud = {
        "duration": 8.0,
        "beat_times": beats,
        "energy_curve": loud_curve,
    }
    quiet_segments = build_beat_segments(quiet, CONFIG)
    loud_segments = build_beat_segments(loud, CONFIG)
    assert len(loud_segments) >= len(quiet_segments)


def test_plan_edit_rejects_scene_shorter_than_hold() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "clip.mp4",
            "info": {"duration": 12.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 2.4, "duration": 2.4, "visual_score": 0.9},
                {"id": 1, "start_time": 2.4, "end_time": 7.0, "duration": 4.6, "visual_score": 0.4},
                {"id": 2, "start_time": 7.0, "end_time": 12.0, "duration": 5.0, "visual_score": 0.4},
            ],
        }
    ]
    rhythm = {"duration": 4.5, "bpm": 120, "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]}
    plan = plan_edit(videos, rhythm, CONFIG)
    for clip in plan["clips"]:
        scene = next(item for item in videos[0]["scenes"] if item["id"] == clip["scene_id"])
        assert clip["source_start"] + clip["source_duration"] <= scene["end_time"] + 0.02
        assert clip["timeline_end"] - clip["timeline_start"] <= scene["duration"] + 0.02


def test_plan_edit_uses_available_scenes() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 24.0},
            "scenes": _scenes(4, 6.0),
        }
    ]
    rhythm = {"duration": 6.0, "bpm": 120, "beat_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]}
    plan = plan_edit(videos, rhythm, CONFIG)
    assert plan["clip_count"] >= 1
    assert all(clip["video_id"] == "video_00" for clip in plan["clips"])
    covered = sum(clip["source_duration"] for clip in plan["clips"])
    assert covered >= 5.5


def test_plan_edit_prefers_character_scenes() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 8.0},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 4.0,
                    "duration": 4.0,
                    "visual_score": 0.9,
                    "character_score": 0.1,
                },
                {
                    "id": 1,
                    "start_time": 4.0,
                    "end_time": 8.0,
                    "duration": 4.0,
                    "visual_score": 0.2,
                    "character_score": 0.95,
                },
            ],
        }
    ]
    rhythm = {"duration": 4.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0]}
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "reuse_penalty": 0.0,
            "visual_weight": 0.2,
            "character_weight": 0.7,
        },
    }
    plan = plan_edit(videos, rhythm, config)
    assert plan["clips"][0]["scene_id"] == 1


def test_chorus_creates_denser_cuts_than_intro() -> None:
    beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5]
    intro = {
        "duration": 12.0,
        "beat_times": beats,
        "energy_curve": [{"time": item, "value": 0.4} for item in beats],
        "sections": [{"start": 0.0, "end": 12.0, "label": "intro"}],
    }
    chorus = {
        "duration": 12.0,
        "beat_times": beats,
        "energy_curve": [{"time": item, "value": 0.4} for item in beats],
        "sections": [{"start": 0.0, "end": 12.0, "label": "chorus"}],
    }
    intro_segments = build_beat_segments(intro, CONFIG)
    chorus_segments = build_beat_segments(chorus, CONFIG)
    assert len(chorus_segments) >= len(intro_segments)


def test_plan_edit_matches_lyric_to_close_shot() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 8.0},
            "scenes": [
                {
                    "id": 0,
                    "start_time": 0.0,
                    "end_time": 4.0,
                    "duration": 4.0,
                    "visual_score": 0.55,
                    "shot_scale": "wide",
                    "mood": "calm",
                    "motion": 0.02,
                    "caption": "遠景，平穩，動作小",
                },
                {
                    "id": 1,
                    "start_time": 4.0,
                    "end_time": 8.0,
                    "duration": 4.0,
                    "visual_score": 0.55,
                    "shot_scale": "close",
                    "mood": "calm",
                    "motion": 0.02,
                    "caption": "近景，平穩，動作小",
                },
            ],
        }
    ]
    rhythm = {
        "duration": 4.0,
        "bpm": 120,
        "beat_times": [1.0, 2.0, 3.0],
        "sections": [{"start": 0.0, "end": 4.0, "label": "verse"}],
    }
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "reuse_penalty": 0.0,
            "visual_weight": 0.2,
            "character_weight": 0.0,
        },
    }
    plan = plan_edit(
        videos,
        rhythm,
        config,
        lyrics=[{"start": 0.0, "end": 4.0, "text": "看著你的眼睛"}],
    )
    assert plan["clips"][0]["scene_id"] == 1
    assert plan["clips"][0]["section"] == "verse"
    assert "眼睛" in plan["clips"][0]["lyric"]


def test_plan_edit_assigns_section_transitions() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 36.0},
            "scenes": [
                {**scene, "shot_scale": "wide" if scene["id"] % 2 == 0 else "close"}
                for scene in _scenes(8, 6.0)
            ],
        }
    ]
    rhythm = {
        "duration": 8.0,
        "bpm": 120,
        "beat_times": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "sections": [
            {"start": 0.0, "end": 3.0, "label": "intro"},
            {"start": 3.0, "end": 8.0, "label": "chorus"},
        ],
    }
    plan = plan_edit(videos, rhythm, CONFIG)
    assert len(plan["clips"]) >= 2
    assert plan["clips"][0]["transition"] == "fade"
    assert plan["clips"][-1]["transition"] == "fade"
    chorus_entry = next(clip for clip in plan["clips"] if clip["section"] == "chorus")
    assert chorus_entry["transition"] in {"flash", "fade"}
    assert all(clip.get("transition") for clip in plan["clips"])
    used = [(clip["video_id"], clip["scene_id"]) for clip in plan["clips"]]
    assert len(used) == len(set(used))


def test_plan_edit_can_choose_a_late_high_scoring_scene() -> None:
    scenes = []
    for index in range(24):
        scenes.append(
            {
                "id": index,
                "start_time": float(index * 4),
                "end_time": float(index * 4 + 4),
                "duration": 4.0,
                "visual_score": 0.4,
                "character_score": 0.1,
            }
        )
    scenes[-1]["visual_score"] = 0.99
    scenes[-1]["character_score"] = 0.9
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 96.0},
            "scenes": scenes,
        }
    ]
    rhythm = {"duration": 3.0, "bpm": 120, "beat_times": [1.0, 2.0]}
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "reuse_penalty": 0.0,
            "visual_weight": 0.45,
            "character_weight": 0.12,
            "spread_weight": 0.0,
        },
    }
    plan = plan_edit(videos, rhythm, config)
    assert plan["clips"][0]["scene_id"] == 23


def test_plan_edit_spreads_later_picks_away_from_used_times() -> None:
    scenes = [
        {
            "id": 0,
            "start_time": 0.0,
            "end_time": 4.0,
            "duration": 4.0,
            "visual_score": 0.9,
            "character_score": 0.2,
        },
        {
            "id": 1,
            "start_time": 4.0,
            "end_time": 8.0,
            "duration": 4.0,
            "visual_score": 0.88,
            "character_score": 0.2,
        },
        {
            "id": 2,
            "start_time": 80.0,
            "end_time": 84.0,
            "duration": 4.0,
            "visual_score": 0.86,
            "character_score": 0.2,
        },
    ]
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 84.0},
            "scenes": scenes,
        }
    ]
    rhythm = {"duration": 6.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0, 4.0, 5.0]}
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "reuse_penalty": 0.0,
            "visual_weight": 0.45,
            "character_weight": 0.0,
            "spread_weight": 0.2,
            "spread_span_sec": 40.0,
        },
    }
    plan = plan_edit(videos, rhythm, config)
    used = [clip["scene_id"] for clip in plan["clips"]]
    assert used[0] == 0
    assert 2 in used
    assert 1 not in used or used.index(2) < used.index(1)


def test_long_tail_without_beats_does_not_invent_offbeat_cuts() -> None:
    rhythm = {"duration": 10.0, "bpm": 60, "beat_times": [1.0, 2.0, 3.0, 4.0], "onset_times": [1.0, 2.0, 3.0, 4.0]}
    segments = build_beat_segments(rhythm, CONFIG)
    assert segments[-1]["end"] == 10.0
    anchors = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    for segment in segments:
        assert min(abs(segment["start"] - item) for item in anchors) <= 0.08
        assert min(abs(segment["end"] - item) for item in anchors) <= 0.08


def test_late_first_beat_still_cuts_on_bpm_grid() -> None:
    rhythm = {
        "duration": 16.0,
        "bpm": 96.0,
        "beat_times": [13.073, 13.698, 14.323, 14.948, 15.573],
        "sections": [{"start": 0.0, "end": 16.0, "label": "intro"}],
    }
    config = {
        "rhythm": {"beats_per_cut": 0},
        "editing": {
            "hold_min_sec": 3.0,
            "hold_target_sec": 4.0,
            "hold_max_sec": 5.0,
            "max_clip_length": 8.0,
            "insert_mode": "rare",
        },
    }
    segments = build_beat_segments(rhythm, config)
    assert segments[0]["start"] == 0.0
    assert segments[-1]["end"] == 16.0
    assert max(item["end"] - item["start"] for item in segments) <= 8.05
    interval = 60.0 / 96.0
    for segment in segments[1:-1]:
        beats = (segment["end"] - segment["start"]) / interval
        assert abs(beats - round(beats)) <= 0.2


def test_dense_style_cuts_more_than_balanced() -> None:
    beats = [round(0.4 * index, 3) for index in range(1, 40)]
    rhythm = {
        "duration": 16.0,
        "bpm": 150,
        "beat_times": beats,
        "onset_times": beats,
        "sections": [{"start": 0.0, "end": 16.0, "label": "chorus"}],
        "energy_curve": [{"time": item, "value": 0.9} for item in beats],
    }
    balanced = build_beat_segments(rhythm, {"editing": {"insert_mode": "chorus", "hold_target_sec": 4.0}})
    dense = build_beat_segments(
        rhythm,
        {"editing": {"insert_mode": "energy", "insert_group": 4, "hold_target_sec": 3.2, "hold_max_sec": 4.6}},
    )
    assert len(dense) >= len(balanced)
    for segment in dense[1:-1]:
        nearest = min(abs(segment["start"] - beat) for beat in beats)
        assert nearest <= 0.08


def test_chorus_inserts_return_to_holds() -> None:
    beats = [round(0.5 * index, 3) for index in range(1, 40)]
    rhythm = {
        "duration": 20.0,
        "bpm": 120,
        "beat_times": beats,
        "sections": [{"start": 0.0, "end": 20.0, "label": "chorus"}],
    }
    segments = build_beat_segments(
        rhythm,
        {"editing": {"insert_mode": "chorus", "insert_group": 3, "hold_target_sec": 4.0, "hold_min_sec": 3.0}},
    )
    lengths = [round(item["end"] - item["start"], 3) for item in segments]
    assert any(span <= 1.3 for span in lengths)
    assert any(span >= 2.8 for span in lengths)


def test_hold_length_follows_beat_interval() -> None:
    beats = [round(0.65 * index, 3) for index in range(1, 30)]
    rhythm = {
        "duration": 20.0,
        "bpm": 92.29,
        "beat_times": beats,
        "sections": [{"start": 0.0, "end": 20.0, "label": "verse"}],
    }
    segments = build_beat_segments(rhythm, {"editing": {"hold_min_sec": 3.0, "hold_target_sec": 4.0, "hold_max_sec": 5.0}})
    body = [item["end"] - item["start"] for item in segments[:-1]]
    assert body
    assert all(2.4 <= span <= 5.4 for span in body)


def test_plan_edit_skips_text_and_static_scenes() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 12.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 4.0, "duration": 4.0, "visual_score": 0.99, "has_text": True},
                {"id": 1, "start_time": 4.0, "end_time": 8.0, "duration": 4.0, "visual_score": 0.98, "static": True},
                {"id": 2, "start_time": 8.0, "end_time": 12.0, "duration": 4.0, "visual_score": 0.4},
                {"id": 3, "start_time": 12.0, "end_time": 16.0, "duration": 4.0, "visual_score": 0.35},
            ],
        }
    ]
    rhythm = {"duration": 2.0, "bpm": 120, "beat_times": [1.0]}
    plan = plan_edit(videos, rhythm, CONFIG)
    assert all(clip["scene_id"] in {2, 3} for clip in plan["clips"])


def test_plan_edit_uses_text_scenes_when_clean_scenes_run_out() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 12.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 4.0, "duration": 4.0, "visual_score": 0.4},
                {"id": 1, "start_time": 4.0, "end_time": 8.0, "duration": 4.0, "visual_score": 0.9, "has_text": True},
                {"id": 2, "start_time": 8.0, "end_time": 12.0, "duration": 4.0, "visual_score": 0.8, "has_text": True},
            ],
        }
    ]
    rhythm = {"duration": 6.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0, 4.0, 5.0]}
    plan = plan_edit(videos, rhythm, CONFIG)
    assert {clip["scene_id"] for clip in plan["clips"]} <= {0, 1, 2}
    assert any(clip["scene_id"] == 0 for clip in plan["clips"])
    assert any(clip["scene_id"] in {1, 2} for clip in plan["clips"])


def test_plan_edit_rejects_when_unique_scenes_run_out() -> None:
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 6.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 3.0, "duration": 3.0},
                {"id": 1, "start_time": 3.0, "end_time": 6.0, "duration": 3.0},
            ],
        }
    ]
    rhythm = {"duration": 8.0, "bpm": 120, "beat_times": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}
    try:
        plan_edit(videos, rhythm, CONFIG)
        assert False, "expected unique scene shortage"
    except ValueError as exc:
        assert "不重複" in str(exc)
