from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.similarity import assign_scene_groups
from auto_amv.pipeline.vectors import attach_scene_vectors, build_scene_vector, cosine_similarity


def test_scene_groups_join_adjacent_similar_shots() -> None:
    signature = {"thumb": [10] * 48, "hist": [0.2] * 32, "mean": 40}
    scenes = [
        {"id": 0, "start_time": 0.0, "end_time": 2.0, "signature": signature},
        {"id": 1, "start_time": 2.1, "end_time": 4.0, "signature": signature},
        {"id": 2, "start_time": 8.0, "end_time": 10.0, "signature": {"thumb": [200] * 48, "hist": [0.01] * 32, "mean": 200}},
    ]
    grouped = assign_scene_groups(scenes, {"editing": {"scene_group_gap_sec": 0.45}})
    assert grouped[0]["scene_group"] == grouped[1]["scene_group"]
    assert grouped[2]["scene_group"] != grouped[0]["scene_group"]


def test_vectors_are_normalized_and_comparable() -> None:
    scene = {
        "signature": {"hist": [0.1] * 32, "mean": 80},
        "features": {"brightness": 80},
        "motion": 0.05,
        "shot_scale": "close",
        "mood": "calm",
        "start_time": 10.0,
        "end_time": 12.0,
    }
    vector = build_scene_vector(scene, 0, 2, {"start": 0.0, "end": 20.0})
    attached = attach_scene_vectors([scene], 0, 1, {"start": 0.0, "end": 20.0})
    assert attached[0]["vector"]
    assert cosine_similarity(vector, vector) > 0.99


def test_plan_edit_keeps_similar_vectors_inside_a_section() -> None:
    close = [1.0, 0.0, 0.0]
    near = [0.96, 0.2, 0.0]
    far = [0.0, 1.0, 0.0]
    videos = [
        {
            "id": "video_00",
            "path": "a.mp4",
            "info": {"duration": 18.0},
            "scenes": [
                {"id": 0, "start_time": 0.0, "end_time": 3.0, "duration": 3.0, "visual_score": 0.5, "vector": close, "motion": 0.05},
                {"id": 1, "start_time": 3.0, "end_time": 6.0, "duration": 3.0, "visual_score": 0.5, "vector": far, "motion": 0.05},
                {"id": 2, "start_time": 6.0, "end_time": 9.0, "duration": 3.0, "visual_score": 0.5, "vector": near, "motion": 0.05},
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
        "rhythm": {"beats_per_cut": 2},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 2.0,
            "visual_weight": 0.1,
            "character_weight": 0.0,
            "spread_weight": 0.0,
            "vector_continuity": 0.8,
            "vector_contrast": 0.2,
        },
    }
    plan = plan_edit(videos, rhythm, config)
    used = [clip["scene_id"] for clip in plan["clips"]]
    assert used[0] in {0, 2}
    if len(used) > 1:
        assert set(used[:2]) == {0, 2}
