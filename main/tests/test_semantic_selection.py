import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from auto_amv.api import review
from auto_amv.pipeline import embeddings, planner, refine, similarity, text_detect
from auto_amv.pipeline import project_edit as edit
from auto_amv.pipeline.director import _public_scenes, _resolve_llm_plan, direct_edit
from auto_amv.pipeline.draft_edit import resolve_draft
from auto_amv.pipeline.edit_schema import validate_edit
from auto_amv.pipeline.fit_score import blend_similarity, score_edit
from auto_amv.pipeline.llm_agent import _public_config, run_cut_agent
from auto_amv.pipeline.planner import plan_edit
from auto_amv.pipeline.rerender_edit import prepare_rerender

MODEL = "test-model"
SMALL = [0.40, 0.30, 0.46, 0.33, 0.03, 0.0018]
# Mildly over the height limit: one such sample does not mark the whole scene.
MILD = [0.40, 0.30, 0.50, 0.38, 0.08, 0.008]
# Tolerable unless subtitles sit at the top of the frame.
TOP = [0.40, 0.15, 0.55, 0.20, 0.05, 0.0075]
MOVED = {"x": 0.5, "y": 0.2}


def _config(work=None, **editing):
    config = {
        "rhythm": {"beats_per_cut": 4},
        "editing": {
            "min_clip_length": 1.0,
            "max_clip_length": 4.0,
            "hold_min_sec": 3.0,
            "hold_target_sec": 4.0,
            "hold_max_sec": 4.0,
            "insert_mode": "rare",
            "spread_weight": 0.0,
            "visual_weight": 0.45,
            "character_weight": 0.0,
            **editing,
        },
    }
    if work is not None:
        config["runtime"] = {"work_dir": str(work)}
    return config


def _rhythm(count=1, sections=None):
    duration = 4.0 * count
    rhythm = {"duration": duration, "bpm": 60, "beat_times": []}
    if sections:
        rhythm["sections"] = sections
    return rhythm


def _videos(count=4, length=4.0, path="missing.mp4"):
    scenes = [
        {"id": i, "start_time": i * length, "end_time": (i + 1) * length, "duration": length,
         "visual_score": 0.5, "caption": f"鏡頭{i}"}
        for i in range(count)
    ]
    return [{"id": "video_00", "path": path, "info": {"duration": count * length}, "scenes": scenes}]


def _axis(i, dim=8):
    vector = np.zeros(dim, np.float32)
    vector[i] = 1.0
    return vector


def _mix(i, j, amount=0.6):
    return _axis(i) + amount * _axis(j)


def _embed(work, videos, vectors):
    refs = embeddings.save(work, "video_00", np.stack(vectors), MODEL)
    for scene, ref in zip(videos[0]["scenes"], refs):
        scene["embedding"] = ref
    return videos


def _store_lyrics(work, pairs):
    embeddings._save(
        Path(work) / embeddings.FOLDER / embeddings.LYRICS,
        keys=np.array([embeddings._key(text) for text, _ in pairs]),
        vectors=np.stack([v for _, v in pairs]).astype(np.float16),
        model=np.array(MODEL),
    )


def _samples(scene, blocking=(), box=MILD, times=None):
    times = times or text_detect.sample_times(scene["start_time"], scene["end_time"])
    samples = [text_detect.make_sample(t, {"boxes": [list(box)] if i in blocking else []})
               for i, t in enumerate(times)]
    scene.update(text_detect.summarize(samples))
    return scene


def _ids(plan):
    return [clip["scene_id"] for clip in plan["clips"]]


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _job(directory, videos, rhythm, lyrics=None, plan=None):
    work = directory / "work"
    _write(work / "scenes.json", videos)
    _write(work / "rhythm.json", rhythm)
    if lyrics is not None:
        _write(work / "lyrics.json", lyrics)
    if plan is not None:
        _write(work / "edit_decision.json", plan)
    return work


def _cuts(count):
    return {"revision": 1, "applied_segments": [], "pending": True,
            "segments": [edit.new_segment(i + 1, i * 4.0, i * 4.0 + 4.0) for i in range(count)]}


def _plan(videos, ids, section="verse"):
    clips = []
    for index, scene_id in enumerate(ids):
        scene = videos[0]["scenes"][scene_id]
        clips.append({"index": index, "timeline_start": index * 4.0, "timeline_end": index * 4.0 + 4.0,
                      "video_id": "video_00", "video_path": videos[0]["path"], "scene_id": scene_id,
                      "source_start": scene["start_time"], "source_duration": 4.0, "transition": "cut",
                      "section": section, "vector": scene.get("vector")})
    return {"audio_duration": 4.0 * len(ids), "clips": clips}


LYRIC = [{"start": 0.0, "end": 4.0, "text": "ocean waves"}]
VERSE = [{"start": 0.0, "end": 8.0, "label": "verse"}]
SPLIT = [{"start": 0.0, "end": 4.0, "label": "verse"}, {"start": 4.0, "end": 8.0, "label": "bridge"}]


@pytest.fixture(autouse=True)
def _even_segments(monkeypatch):
    def segments(rhythm, config):
        return [{"start": i * 4.0, "end": i * 4.0 + 4.0} for i in range(int(rhythm["duration"] // 4))]

    monkeypatch.setattr(planner, "build_beat_segments", segments)


# Planner: semantic scoring

def test_planner_prefers_semantic_lyric_match(tmp_path):
    videos = _embed(tmp_path, _videos(), [_axis(i) for i in range(4)])
    _store_lyrics(tmp_path, [("ocean waves", _axis(2))])
    assert _ids(plan_edit(videos, _rhythm(), _config(), lyrics=LYRIC)) == [0]
    plan = plan_edit(videos, _rhythm(), _config(tmp_path), lyrics=LYRIC)
    assert _ids(plan) == [2]
    json.dumps(plan)
    assert not {"embedding", "semantic_row", "text_samples"} & set(plan["clips"][0])
    assert _ids(plan_edit(videos, _rhythm(), _config(tmp_path, semantic_lyric_weight=0.0), lyrics=LYRIC)) == [0]


def test_keyword_bonus_is_scaled_only_with_semantic_match(tmp_path):
    videos = _embed(tmp_path, _videos(3), [_axis(0), _axis(1), _axis(2)])
    scenes = videos[0]["scenes"]
    scenes[1]["shot_scale"] = "close"  # keyword bonus 0.14
    scenes[0]["visual_score"] = 0.5 + 0.12 / 0.45
    lyrics = [{"start": 0.0, "end": 4.0, "text": "你"}]
    _store_lyrics(tmp_path, [("你", _axis(5))])  # matches no scene, so every semantic bonus is 0
    assert _ids(plan_edit(videos, _rhythm(), _config(), lyrics=lyrics)) == [1]
    assert _ids(plan_edit(videos, _rhythm(), _config(tmp_path), lyrics=lyrics)) == [0]
    assert _ids(plan_edit(videos, _rhythm(), _config(tmp_path, keyword_lyric_scale=1.0), lyrics=lyrics)) == [1]
    scenes[1].pop("embedding")
    assert _ids(plan_edit(videos, _rhythm(), _config(tmp_path), lyrics=lyrics)) == [1]


def _flow_videos(work):
    videos = _embed(work, _videos(), [_axis(0), _axis(1), _mix(0, 2), _axis(3)])
    videos[0]["scenes"][0]["visual_score"] = 0.95
    return videos


def test_planner_flow_rewards_continuity_and_contrast(tmp_path):
    videos = _flow_videos(tmp_path)
    assert _ids(plan_edit(videos, _rhythm(2, VERSE), _config())) == [0, 1]
    assert _ids(plan_edit(videos, _rhythm(2, VERSE), _config(tmp_path))) == [0, 2]
    videos[0]["scenes"][1], videos[0]["scenes"][2] = (
        {**videos[0]["scenes"][1], "embedding": videos[0]["scenes"][2]["embedding"]},
        {**videos[0]["scenes"][2], "embedding": videos[0]["scenes"][1]["embedding"]},
    )
    assert _ids(plan_edit(videos, _rhythm(2, SPLIT), _config(tmp_path))) == [0, 2]
    # Without sections there is no flow preference.
    assert _ids(plan_edit(videos, _rhythm(2), _config(tmp_path))) == [0, 1]


def test_near_duplicate_is_only_a_soft_penalty(tmp_path):
    videos = _embed(tmp_path, _videos(3), [_axis(0), _mix(0, 1, 0.05), _axis(2)])
    videos[0]["scenes"][0]["visual_score"] = 0.95
    assert _ids(plan_edit(videos, _rhythm(2), _config(tmp_path))) == [0, 2]
    plan = plan_edit(videos, _rhythm(3), _config(tmp_path))
    assert sorted(_ids(plan)) == [0, 1, 2]
    validate_edit(plan, videos, 12.0)


def test_missing_or_broken_vectors_keep_old_behaviour(tmp_path):
    videos = _videos()
    videos[0]["scenes"][1].update(shot_scale="close", text_score=0.4, text_method="rules")
    lyrics = [{"start": 0.0, "end": 8.0, "text": "你"}]
    before = plan_edit(videos, _rhythm(2, VERSE), _config(), lyrics=lyrics)
    assert plan_edit(videos, _rhythm(2, VERSE), _config(tmp_path), lyrics=lyrics) == before
    _embed(tmp_path, videos, [_axis(i) for i in range(4)])
    _store_lyrics(tmp_path, [("你", np.ones(3, np.float32))])  # wrong dimension
    assert plan_edit(videos, _rhythm(2, VERSE), _config(tmp_path), lyrics=lyrics) == before
    (tmp_path / embeddings.FOLDER / "video_00.npz").unlink()
    assert plan_edit(videos, _rhythm(2, VERSE), _config(tmp_path), lyrics=lyrics) == before


# Planner: stored text samples

def test_small_text_penalty(tmp_path):
    videos = _videos(2)
    _samples(videos[0]["scenes"][0], blocking=(1,), box=SMALL)
    assert videos[0]["scenes"][0]["text_score"] > 0 and not videos[0]["scenes"][0]["has_text"]
    assert _ids(plan_edit(videos, _rhythm(), _config())) == [1]
    assert _ids(plan_edit(videos, _rhythm(), _config(small_text_penalty=0.0))) == [0]
    videos[0]["scenes"][0].update(text_method="rules", text_samples=[])
    assert _ids(plan_edit(videos, _rhythm(), _config())) == [0]


def _no_decode(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("video must not be decoded")

    monkeypatch.setattr(planner.cv2, "VideoCapture", fail)


def test_stored_samples_find_offset_between_blocking_spans(tmp_path, monkeypatch):
    _no_decode(monkeypatch)
    path = tmp_path / "a.mp4"
    path.write_bytes(b"x")
    videos = _videos(1, 20.0, str(path))
    scene = _samples(videos[0]["scenes"][0], blocking=(1, 6), times=[1.0 * (2 * i + 1) for i in range(10)])
    scene["has_text"] = False  # blocked spans [2, 4) and [12, 14)
    candidate = {"scene_start": 0.0, "scene_end": 20.0, "video_path": str(path),
                 "text_samples": scene["text_samples"]}
    # The fixed offsets 0, 6.25 and 12.5 and the preferred 1.0 all touch text.
    start = planner._text_free_start(candidate, 1.0, 7.5, 0.72)
    assert 4.0 <= start <= 4.01
    assert not planner._window_has_text(candidate, start, 7.5, 0.72)
    before = planner._text_free_start(candidate, 5.0, 7.5, 0.72)
    assert 4.49 <= before <= 4.5
    clip = plan_edit(videos, _rhythm(), _config())["clips"][0]
    assert clip["source_start"] == 8.0


def test_planner_moves_inside_scene_and_skips_blocked_scene(monkeypatch):
    _no_decode(monkeypatch)
    videos = _videos(2, 12.0)
    for scene in videos[0]["scenes"]:
        _samples(scene, blocking=(2,))
    clip = plan_edit(videos, _rhythm(), _config())["clips"][0]
    assert not text_detect.window_has_text(videos[0]["scenes"][0]["text_samples"], clip["source_start"], 4.0)

    videos = _videos(2)
    _samples(videos[0]["scenes"][0], blocking=(2,))
    _samples(videos[0]["scenes"][1])
    config = _config(small_text_penalty=0.0)
    assert _ids(plan_edit(videos, _rhythm(), config)) == [1]
    # When nothing else is left, the scene is still usable.
    assert sorted(_ids(plan_edit(videos, _rhythm(2), config))) == [0, 1]


def test_moved_subtitles_change_what_is_avoided():
    videos = _videos(2)
    _samples(videos[0]["scenes"][0], blocking=(2,), box=TOP)
    _samples(videos[0]["scenes"][1])
    config = _config(small_text_penalty=0.0)
    assert _ids(plan_edit(videos, _rhythm(), config)) == [0]
    assert _ids(plan_edit(videos, _rhythm(), {**config, "subtitles": MOVED})) == [1]


def test_fallback_downscales_and_caches(tmp_path, monkeypatch):
    path = tmp_path / "a.mp4"
    path.write_bytes(b"x")
    opened, shapes = [], []

    class Capture:
        def __init__(self, name):
            opened.append(name)

        def isOpened(self):
            return True

        def set(self, *args):
            pass

        def read(self):
            return True, np.zeros((1080, 1920, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(planner.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(planner, "frame_has_text", lambda frame, threshold: shapes.append(frame.shape) or False)
    candidate = {"scene_start": 0.0, "scene_end": 8.0, "video_path": str(path)}
    cache = {}
    assert planner._text_free_start(candidate, 2.0, 4.0, 0.72, cache=cache) == 2.0
    assert shapes == [(720, 1280, 3)] * 7
    assert planner._text_free_start(candidate, 2.0, 4.0, 0.72, cache=cache) == 2.0
    assert len(shapes) == 7 and len(opened) == 1
    assert planner._window_has_text(candidate, 2.0, 4.0, 0.72) is False
    assert len(shapes) == 14

    monkeypatch.setattr(planner, "frame_has_text", lambda frame, threshold: True)
    assert planner._text_free_start(candidate, 2.0, 4.0, 0.72, cache={}) is None
    missing = {**candidate, "video_path": str(tmp_path / "none.mp4")}
    assert planner._text_free_start(missing, 2.0, 4.0, 0.72) == 2.0
    assert planner._text_free_start(missing, 2.0, 9.0, 0.72, cache={}) == 2.0


# Fixed cuts

def test_plan_fixed_uses_stored_vectors_without_inference(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("no inference in plan_fixed")

    monkeypatch.setattr(embeddings, "prepare_lyrics", fail)
    work = tmp_path / "work"
    videos = _embed(work, _videos(), [_axis(i) for i in range(4)])
    _store_lyrics(work, [("ocean waves", _axis(3))])
    _job(tmp_path, videos, _rhythm(), LYRIC)
    plan = edit.plan_fixed(tmp_path, _cuts(1), {})
    assert _ids(plan) == [3]
    json.dumps(plan)
    _write(work / "lyrics.json", [{"start": 0.0, "end": 4.0, "text": "never encoded"}])
    assert _ids(edit.plan_fixed(tmp_path, _cuts(1), {})) == [0]


def test_plan_fixed_flow_and_duplicates(tmp_path):
    work = tmp_path / "work"
    videos = _flow_videos(work)
    _job(tmp_path, videos, _rhythm(2, VERSE))
    assert _ids(edit.plan_fixed(tmp_path, _cuts(2), {})) == [0, 2]
    videos = _embed(work, _videos(3), [_axis(0), _mix(0, 1, 0.05), _axis(2)])
    videos[0]["scenes"][0]["visual_score"] = 0.95
    _job(tmp_path, videos, _rhythm(3))
    assert _ids(edit.plan_fixed(tmp_path, _cuts(3), {})) == [0, 2, 1]


def test_plan_fixed_avoids_text(tmp_path):
    videos = _videos(3, 12.0)
    scenes = videos[0]["scenes"]
    _samples(scenes[0], blocking=(2,))
    _job(tmp_path, videos, _rhythm())
    assert _ids(edit.plan_fixed(tmp_path, _cuts(1), {})) == [1]
    clip = edit.plan_fixed(tmp_path, _cuts(1), {"editing": {"small_text_penalty": 0.0}})["clips"][0]
    assert clip["scene_id"] == 0
    assert not text_detect.window_has_text(scenes[0]["text_samples"], clip["source_start"], 4.0)

    videos = _videos(2)
    _samples(videos[0]["scenes"][0], blocking=(2,), box=TOP)
    videos[0]["scenes"][0]["visual_score"] = 0.9
    _job(tmp_path, videos, _rhythm(2))
    assert _ids(edit.plan_fixed(tmp_path, _cuts(2), {})) == [0, 1]
    assert _ids(edit.plan_fixed(tmp_path, _cuts(2), {"subtitles": MOVED})) == [1, 0]


# Refinement

def _refine_videos(work):
    shared = 1.5 * _axis(7)
    videos = _embed(work, _videos(), [shared + _axis(0), -_axis(7) + 2 * _axis(1), shared + _mix(0, 2, 1.0), shared + 1.5 * _axis(3)])
    for scene in videos[0]["scenes"]:
        scene["vector"] = [1.0, 0.0]
    videos[0]["scenes"][1]["vector"] = [0.6, 0.8]
    return videos


def test_fit_score_blends_semantic_similarity(tmp_path):
    videos = _refine_videos(tmp_path)
    plan, rhythm = _plan(videos, [0, 1]), _rhythm(2, VERSE)
    plain = score_edit(plan, videos, rhythm, config=_config())
    assert plain["continuity"] == pytest.approx(0.6)
    blended = score_edit(plan, videos, rhythm, config=_config(tmp_path))
    assert blended["continuity"] < plain["continuity"]
    index = embeddings.build_index(tmp_path, videos, {})
    assert score_edit(plan, videos, rhythm, config=_config(), semantic_index=index) == blended
    assert score_edit(plan, videos, rhythm, config=_config(tmp_path, semantic_blend=0.0)) == plain
    json.dumps(blended)
    assert blend_similarity(0.3, index, {"video_id": "x", "scene_id": 0}, plan["clips"][0], 0.4) == 0.3


def test_refine_prefers_semantically_close_replacement(tmp_path):
    videos = _refine_videos(tmp_path)
    videos[0]["scenes"][1]["vector"] = [0.552, 0.8338]
    plan, rhythm = _plan(videos, [0, 1]), _rhythm(2, VERSE)
    weak = {"issues": [{"kind": "weak_continuity", "index": 1}]}
    assert _ids(refine.adjust_edit(plan, videos, rhythm, weak, _config())[0]) == [0, 2]
    videos[0]["scenes"][3]["visual_score"] = 0.51
    assert _ids(refine.adjust_edit(plan, videos, rhythm, weak, _config())[0]) == [0, 3]
    assert _ids(refine.adjust_edit(plan, videos, rhythm, weak, _config(tmp_path))[0]) == [0, 2]
    assert _ids(refine.refine_edit(plan, videos, rhythm, config=_config())["plan"]) == [0, 1]
    result = refine.refine_edit(plan, videos, rhythm, config=_config(tmp_path))
    assert _ids(result["plan"]) == [0, 2]
    json.dumps(result)


def test_refine_avoids_stored_text():
    videos = _videos(3, 12.0)
    _samples(videos[0]["scenes"][1], blocking=(2,))
    plan = _plan(videos, [0])
    clip = refine.replace_clip(plan, videos, 0, "video_00", 1)["clips"][0]
    assert not text_detect.window_has_text(videos[0]["scenes"][1]["text_samples"], clip["source_start"], 4.0)

    videos = _videos(4)
    _samples(videos[0]["scenes"][2], blocking=(2,))
    weak = {"issues": [{"kind": "weak_continuity", "index": 1}]}
    updated, _ = refine.adjust_edit(_plan(videos, [0, 1]), videos, _rhythm(2), weak,
                                    _config(small_text_penalty=0.0))
    assert _ids(updated) == [0, 3]


# LLM path and callers

def _chat(steps, seen):
    queue = list(steps)

    def chat(**kwargs):
        seen.append(json.dumps(kwargs["messages"], ensure_ascii=False))
        if not queue:
            return {"choices": [{"message": {"content": "ready"}}]}
        name, arguments = queue.pop(0)
        call = {"id": f"c{len(queue)}", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    return chat


def test_llm_path_sends_tags_and_uses_vectors(tmp_path):
    work = tmp_path / "hidden-work"
    videos = _embed(work, _videos(), [_axis(i) for i in range(4)])
    _store_lyrics(work, [("ocean waves", _axis(2))])
    videos[0]["scenes"][0]["tags"] = ["海邊", "奔跑"]
    _samples(videos[0]["scenes"][1])
    assert _public_scenes(videos)[0]["tags"] == ["海邊", "奔跑"]
    assert "tags" not in _public_scenes(videos)[1]

    config = _config(work)
    config["runtime"].update(llm_api_key="secret-key", llm_max_tool_steps=8)
    assert "runtime" not in _public_config(config)
    assert "runtime" not in _public_config({"runtime": {"llm_api_key": "k"}})

    seen = []
    steps = [("propose_edit", {}), ("score_edit", {}), ("refine_edit", {})]
    plan = run_cut_agent(videos=videos, rhythm=_rhythm(), lyrics=LYRIC, config=config, chat=_chat(steps, seen))
    assert _ids(plan) == [2]
    assert all(item["ok"] for item in plan["agent_trace"])
    context = json.loads(json.loads(seen[0])[1]["content"])
    assert context["scenes"][0]["tags"] == ["海邊", "奔跑"] and "tags" not in context["scenes"][1]
    for hidden in ("hidden-work", "secret-key", "embedding", "text_samples"):
        assert hidden not in seen[-1]

    steps = [("propose_edit", {}), ("replace_clip", {"index": 0, "video_id": "video_00", "scene_id": 1})]
    plan = run_cut_agent(videos=videos, rhythm=_rhythm(), lyrics=LYRIC, config=config, chat=_chat(steps, []))
    assert _ids(plan) == [1]
    json.dumps(plan)

    proposed = {"clips": [{"video_id": "video_00", "scene_id": 0, "timeline_start": 0, "timeline_end": 4}]}
    resolved = validate_edit(_resolve_llm_plan(proposed, videos, plan), videos, 4.0)
    assert resolved["clips"][0]["caption"] == "鏡頭0"


def test_review_replan_uses_stored_vectors(tmp_path):
    work = tmp_path / "work"
    videos = _embed(work, _videos(), [_axis(i) for i in range(4)])
    _samples(videos[0]["scenes"][0])
    _store_lyrics(work, [("ocean waves", _axis(2))])
    _job(tmp_path, videos, _rhythm(), LYRIC, _plan(videos, [0]))
    config = _config()
    assert _ids(review.replan_review(tmp_path, config)) == [2]
    assert "runtime" not in config
    public = json.dumps([review.load_public_review(tmp_path, "job"), review.list_candidates(tmp_path, 0)])
    assert "embedding" not in public and "text_samples" not in public
    assert direct_edit(videos, _rhythm(), _config(work), lyrics=LYRIC)["clips"][0]["scene_id"] == 2


def test_rerender_and_draft_use_stored_data(tmp_path, monkeypatch):
    work = tmp_path / "work"
    videos = _embed(work, _videos(4, 12.0), [_axis(0), _axis(1), _mix(0, 2), _axis(3)])
    _store_lyrics(work, [("ocean waves", _axis(3))])
    _samples(videos[0]["scenes"][3], blocking=(2,))
    videos[0]["scenes"][3]["tags"] = ["海邊"]
    _job(tmp_path, videos, _rhythm(), LYRIC, _plan(videos, [0]))
    _write(work / "review.json", {"clips": [{"index": 0, "marks": ["replace"]}]})
    prompts = []

    def fake(**kwargs):
        prompts.append(kwargs["messages"][1]["content"])
        return {"choices": [{"message": {"content": '{"changes": []}'}}]}

    monkeypatch.setattr("auto_amv.pipeline.llm_client.chat_completion", fake)
    clip = prepare_rerender(tmp_path, {"render": {}, "runtime": {"llm_api_key": "k"}})["clips"][0]
    assert clip["scene_id"] == 3 and "海邊" in prompts[0]
    assert not text_detect.window_has_text(videos[0]["scenes"][3]["text_samples"], clip["source_start"], 4.0)

    videos[0]["scenes"][0]["static"] = True
    _job(tmp_path, videos, _rhythm(), plan={**_plan(videos, [0]), "draft_pending": True})
    assert _ids(resolve_draft(tmp_path, {"render": {}})) == [2]


# Thumbnail correlation

def _reference(left, right):
    a, b = np.asarray(left, np.float32), np.asarray(right, np.float32)
    if float(np.std(a)) < 1e-3 or float(np.std(b)) < 1e-3:
        return 1.0 if float(np.mean(np.abs(a - b))) < 4.0 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def test_cached_correlation_matches_corrcoef():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, 432)
    thumbs = [np.clip(base + rng.normal(0, s, 432), 0, 255).astype(int).tolist() for s in (0, 10, 40, 80, 200)]
    thumbs += [[100] * 432, [102] * 432, [200] * 432]
    for left in thumbs:
        for right in thumbs:
            expected = _reference(left, right)
            assert similarity._thumb_correlation(left, right) == pytest.approx(expected, abs=1e-6)
            assert similarity._thumb_correlation(left, right) == pytest.approx(expected, abs=1e-6)
            hist = [0.5, 0.5]
            a, b = {"id": 0, "signature": {"thumb": left, "hist": hist}}, {"id": 9, "signature": {"thumb": right, "hist": hist}}
            assert similarity.scenes_are_duplicate(a, b, "v", "w", {"editing": {"duplicate_color": expected}})
            above = float(np.nextafter(expected, 2.0))
            assert not similarity.scenes_are_duplicate(a, b, "v", "w", {"editing": {"duplicate_color": above}})


def test_correlation_cache_is_bounded_and_sees_edits(monkeypatch):
    left, right = [0, 50, 100, 200], [0, 50, 100, 200]
    assert similarity._thumb_correlation(left, right) == pytest.approx(1.0)
    right.reverse()
    assert similarity._thumb_correlation(left, right) == pytest.approx(_reference(left, right))
    assert similarity._thumb_correlation(left, [1, 2]) is None
    monkeypatch.setattr(similarity, "CACHE_LIMIT", 5)
    for i in range(20):
        similarity._thumb_correlation([i, 10, 30], [3, 1, 2])
    assert len(similarity._thumbs.entries) <= 5


def test_new_weights_survive_project_config():
    from auto_amv.core.project_settings import build_project_config, default_project_settings, snapshot_config
    from auto_amv.core.settings import get_settings

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text("utf-8"))
    keys = ("semantic_lyric_weight", "keyword_lyric_scale", "semantic_continuity", "semantic_contrast",
            "semantic_duplicate", "semantic_duplicate_penalty", "semantic_blend", "small_text_penalty")
    snapshot = snapshot_config(get_settings())
    assert "runtime" not in snapshot
    config = build_project_config(snapshot, "balanced", default_project_settings(snapshot))
    for key in keys:
        assert config["editing"][key] == raw["editing"][key]
    index = embeddings.SemanticIndex([("v", 0), ("v", 1)], np.eye(2, dtype=np.float32), {})
    editing = raw["editing"]
    assert (index.lyric_weight, index.continuity, index.contrast, index.duplicate) == (
        editing["semantic_lyric_weight"], editing["semantic_continuity"], editing["semantic_contrast"],
        editing["semantic_duplicate"])
    assert planner._keyword_lyric_scale({}) == editing["keyword_lyric_scale"]
    assert planner._duplicate_penalty({}) == editing["semantic_duplicate_penalty"]
