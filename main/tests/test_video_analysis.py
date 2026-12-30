"""Shared decoding and model-based analysis, using fake models."""
import json
import shutil
import subprocess
from fractions import Fraction

import cv2
import numpy as np
import pytest
import soundfile

from auto_amv.core.cancellation import JobCancelled, cancellation_scope
from auto_amv.core.stage_meter import StageMeter
from auto_amv.pipeline import (beats, embeddings, frame_reader, inference, mcp_tools, oped, rhythm, runner,
                               scene_detector, semantic, shot_model, structure, text_detect, video_analysis)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
COLORS = [(200, 60, 40), (40, 180, 60), (0, 0, 0), (60, 80, 210)]
FPS, SHOT = 12, 36


def picture(color, size=(90, 160)):
    h, w = size
    frame = np.empty((h, w, 3), np.uint8)
    frame[:] = color
    if any(color):
        cv2.circle(frame, (w // 2, h // 2), h // 4, tuple(255 - c for c in color), -1)
    return frame


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("media") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (160, 90))
    for color in COLORS:
        for _ in range(SHOT):
            writer.write(picture(color))
    writer.release()
    return path


WINDOW = {"start": 0.0, "end": 12.0, "duration": 12.0}


class FakeModel:
    def __init__(self, fn, device="cpu"):
        self.fn, self.device, self.closed, self.seen = fn, device, False, 0

    def run(self, x, check=None):
        if check:
            check()
        self.seen += len(x)
        return self.fn(x)

    def close(self):
        self.closed = True


def cut_model(x):
    """Marks the last frame before a visible change, like TransNetV2."""
    out = np.zeros((*x.shape[:2], 2), np.float32)
    change = np.abs(np.diff(x.astype(np.float32), axis=1)).mean(axis=(2, 3, 4)) > 30
    out[:, :-1, 0] = change
    out[:, :-1, 1] = change
    return out


def embed_model(x):
    means = x.mean(axis=(2, 3))
    return semantic.normalize(np.concatenate([means, np.full((len(x), 5), 0.3, np.float32)], 1))


def fail(_):
    raise RuntimeError("broken")


def make_tags(path):
    rows = [("scale", "特寫", "close"), ("scale", "遠景", "wide"), ("people", "單人", "one"),
            ("people", "無人", "none"), ("mood", "平靜", "calm"), ("mood", "緊張", "tense"),
            ("place", "海邊", ""), ("action", "奔跑", ""), ("feeling", "開心", "")]
    vectors = np.zeros((len(rows), 8), np.float32)
    vectors[:, 7] = 1
    for i in (0, 2, 4, 6, 7):
        vectors[i] = [1, 0, 0, 0, 0, 0, 0, 0]
    vectors[8, 6] = 1
    entries = [{"group": g, "label": l, "value": v} for g, l, v in rows]
    np.savez(path, vectors=vectors, entries=np.array(json.dumps(entries)))
    return semantic.TagTable(path)


class FakeText:
    device = "cpu"

    def __init__(self, broken=False):
        self.broken, self.seen, self.closed = broken, 0, False

    def scan(self, frames):
        if self.broken:
            raise RuntimeError("broken")
        self.seen += len(frames)
        big = {"boxes": [[0.2, 0.3, 0.8, 0.5, 0.2, 0.12]]}
        return [big if f[2, 2, 0] > 150 else {"boxes": []} for f in frames]

    def close(self):
        self.closed = True


@pytest.fixture
def models(monkeypatch, tmp_path):
    made = {"transnet": FakeModel(cut_model), "semantic": FakeModel(embed_model), "text_detect": FakeText()}
    table = make_tags(tmp_path / "tags.npz")
    monkeypatch.setattr(semantic, "tag_table", lambda: table)
    monkeypatch.setattr(inference, "open_model", lambda name, *a, **k: made.get(name))
    monkeypatch.setattr(text_detect, "open_detector", lambda config: made.get("text_detect"))
    monkeypatch.setattr(video_analysis, "rule_text_fields",
                        lambda frames, t: {"text_score": 0.0, "has_text": False, "text_version": 99,
                                           "text_method": "rules"})
    return made


ON = {"features": {"transnet": "on", "semantic": "on", "text_detect": "on"},
      "scene_detection": {"min_scene_length": 1.0, "tail_trim_sec": 0.25}}


# --- decoding ---

def test_rate_choice():
    assert frame_reader.choose_rate("2442/100", "24000/1001") == Fraction(24000, 1001)
    assert frame_reader.choose_rate("30/1", "1000/1") == 30
    assert frame_reader.choose_rate("120/1", "120/1") == 60
    assert frame_reader.choose_rate("0/0", None) == 24


@needs_ffmpeg
def test_selected_frames_match_full_decode(clip, monkeypatch):
    stream = frame_reader.open_stream(clip)
    full = frame_reader.read_all(stream, (64, 36), 1.5, None, "bgr24")
    assert abs(len(full) - (4 * SHOT - 18)) <= 1
    monkeypatch.setattr(frame_reader, "SELECT_CHUNK", 3)
    wanted = [0, 5, 6, 17, 18, 40, 70, 100]
    got = dict(frame_reader.read_frames(stream, (64, 36), 1.5, indexes=wanted))
    assert list(got) == wanted
    for i in wanted:
        assert np.abs(got[i].astype(int) - full[i]).mean() < 2


@needs_ffmpeg
def test_variable_frame_rate_keeps_real_time(tmp_path):
    path = tmp_path / "vfr.mkv"
    # One second of red at 10 fps followed by one second of blue at 30 fps.
    graph = ("color=red:s=64x48:r=10:d=1[a];color=blue:s=64x48:r=30:d=1[b];[a][b]concat=n=2:v=1")
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex", graph, "-fps_mode", "vfr", "-c:v", "mjpeg",
                    str(path)], check=True)
    stream = frame_reader.open_stream(path)
    frames = frame_reader.read_all(stream, (16, 12))
    first_blue = int(np.argmax(frames[:, 6, 8, 2] > 128))
    assert abs(first_blue / stream.fps - 1.0) <= 1.0 / stream.fps + 1e-6


@needs_ffmpeg
def test_unreadable_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(frame_reader.DecodeError):
        frame_reader.open_stream(bad)


# --- shots ---

def thumbs(*lengths):
    return np.concatenate([np.full((n, 27, 48, 3), 40 + 60 * (i % 3), np.uint8) for i, n in enumerate(lengths)])


def test_predict_covers_every_frame():
    model = FakeModel(lambda x: np.repeat(x[:, :, 0, 0, :2], 1, 2).astype(np.float32))
    frames = np.zeros((123, 27, 48, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(123)
    assert (shot_model.predict(model, frames)[:, 0] == np.arange(123)).all()


@pytest.mark.parametrize("count", [1, 50, 400, 425, 426, 450, 1000])
def test_streamed_prediction_matches(count):
    model = FakeModel(lambda x: (x[:, :, 0, 0, :2] + x[:, :1, 0, 0, :2] * 0.5 + x[:, -1:, 0, 0, :2] * 0.25))
    frames = np.random.default_rng(0).integers(0, 256, (count, 27, 48, 3), dtype=np.uint8)
    seen, probs = shot_model.predict_stream(model, iter(frames))
    assert (seen == frames).all() and (probs == shot_model.predict(model, frames)).all()


@needs_ffmpeg
def test_decoding_ahead(clip, models, monkeypatch):
    monkeypatch.setattr(inference, "model_expected", lambda *a: True)
    expected = scene_detector.detect_scenes(clip, ON, 0.0, 12.0)
    with video_analysis.VideoAnalyzer(ON) as analyzer:
        analyzer.prefetch(clip, WINDOW, early=True)
        assert analyzer._ahead
        assert analyzer._scenes(clip, 0.0, 12.0) == expected
        analyzer.prefetch(clip, {"start": 2.0, "end": 12.0})
        assert analyzer._scenes(clip, 0.0, 12.0) == expected
        analyzer.prefetch(clip.with_name("missing.avi"), WINDOW)
    analyzer.prefetch(clip, WINDOW, early=True)
    assert not analyzer._ahead


def test_transitions():
    frames = thumbs(50, 50, 60)
    probs = np.zeros((160, 2), np.float32)
    probs[49] = 0.9
    probs[95:110, 1] = 0.8
    hard, soft = shot_model.find_transitions(probs, frames, 25.0, start=10.0)
    assert hard["time"] == 12.0 and not hard["gradual"]
    assert soft["gradual"] and soft["begin"] == pytest.approx(13.8) and soft["end"] == pytest.approx(14.4)


def test_flash_is_not_a_cut():
    frames = thumbs(120)
    frames[50:54] = 255
    probs = np.zeros((120, 2), np.float32)
    probs[[49, 53]] = 0.9
    assert shot_model.find_transitions(probs, frames, 24.0) == []


# --- beats ---

def test_beat_chunks_round_trip():
    for length in (200, 1488, 1500, 4000):
        spec = np.repeat(np.arange(length, dtype=np.float32)[:, None], 2, 1)
        chunks, starts = beats.split(spec)
        assert len({len(c) for c in chunks}) == 1
        assert (beats.merge(chunks, starts, length) == spec).all()


def test_beat_decoding():
    logits = np.full((1000, 2), -5.0, np.float32)
    logits[10::25, 0] = 3
    logits[11::100, 1] = 3
    found, down = beats.decode(logits)
    assert len(found) == 40 and beats.tempo(found) == pytest.approx(120)
    assert down[0] == found[0] == 0.2


def _logits(times, down):
    logits = np.full((int(max(times) * 50) + 50, 2), -5.0, np.float32)
    logits[np.round(np.asarray(times) * 50).astype(int), 0] = 3
    logits[np.round(np.asarray(down) * 50).astype(int), 1] = 3
    return logits


@pytest.mark.parametrize("quick, expected", [(0.3, 0.6), (0.4, 0.4)])
def test_beats_settle_on_one_tempo(quick, expected):
    times = list(np.arange(0, 60 * quick, 2 * quick)) + list(np.arange(60 * quick, 160 * quick, quick))
    down = list(np.arange(0, 160 * quick, 8 * quick))
    logits = _logits(times, down)
    found, bars = beats.steady(*beats.decode(logits), logits)
    assert np.allclose(np.diff(found), expected, atol=0.03)
    assert np.allclose(bars, down, atol=0.03)


def test_stray_and_missing_beats():
    times = [i * 0.5 for i in range(80) if i != 20] + [10.1, 30.12]
    logits = _logits(times, times[::4])
    found, _ = beats.steady(*beats.decode(logits), logits)
    assert len(found) == 80 and np.diff(found).min() > 0.35


def test_beat_fallback(monkeypatch):
    audio = np.zeros(22050 * 4, np.float32)
    for fn in (fail, lambda x: np.full((*x.shape[:2], 2), -5.0, np.float32)):
        model = FakeModel(fn)
        monkeypatch.setattr(inference, "open_model", lambda *a, **k: model)
        notes = []
        with inference.collect_notes(notes):
            assert beats.track(audio, 22050, {}) is None
        assert model.closed and len(notes) == 1


@needs_ffmpeg
def test_rhythm_uses_model_on_full_mix(monkeypatch, tmp_path):
    t = np.arange(22050 * 20) / 22050
    soundfile.write(str(tmp_path / "mix.wav"), 0.5 * np.sin(2 * np.pi * 440 * t), 22050)
    soundfile.write(str(tmp_path / "vocals.wav"), np.zeros_like(t), 22050)
    heard = []

    def track(wave, sr, config):
        heard.append(float(np.abs(wave).max()))
        times = [i * 0.5 for i in range(40)]
        return {"beats": times, "downbeats": times[::4], "bpm": 120.0}

    monkeypatch.setattr(beats, "track", track)
    result = rhythm.analyze_rhythm(tmp_path / "mix.wav", {}, analysis_audio=tmp_path / "vocals.wav")
    assert heard[0] > 0.4 and result["beat_source"] == "beat_this" and len(result["downbeat_times"]) == 10
    assert result["structure_source"] == "heuristic+downbeats"


def test_sections_snap_to_downbeats():
    sections = [{"start": 0.0, "end": 8.6}, {"start": 8.6, "end": 20.0}]
    snapped = structure.snap_to_downbeats(sections, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    assert snapped[0]["end"] == snapped[1]["start"] == 8.0 and sections[0]["end"] == 8.6


# --- semantics ---

def test_shipped_tags_cover_existing_values():
    table = semantic.TagTable()
    values = lambda g: {table.entries[i]["value"] for i in table.groups[g]}
    assert values("scale") == {"close", "medium", "wide"}
    assert values("mood") == {"dark", "vivid", "tense", "calm"}
    assert set(semantic.MIN_SCORE) <= set(table.groups)


def test_describe(tmp_path):
    table = make_tags(tmp_path / "t.npz")
    out = semantic.describe(np.eye(8)[0], {"motion": 0.05, "mood": "dark"}, table)
    assert out["shot_scale"] == "close" and out["mood"] == "calm" and out["motion"] == 0.05
    assert out["tags"] == ["特寫", "單人", "海邊", "奔跑"] and out["caption_source"] == "siglip"
    assert semantic.describe(np.eye(8)[0], {"motion": 0.3}, table)["mood"] == "tense"


def test_semantic_index(tmp_path, monkeypatch):
    vectors = np.eye(8, dtype=np.float32)[:4]
    refs = embeddings.save(tmp_path, "video_00", vectors, semantic.MODEL_ID)
    scenes = [{"id": i, "embedding": r} for i, r in enumerate(refs)]
    scenes += [{"id": 9}, {"id": 10, "embedding": {"file": "../x", "row": 0, "model": semantic.MODEL_ID}}]
    videos = [{"id": "video_00", "scenes": scenes}]
    lyrics = [{"start": 0.0, "end": 2.0, "text": "sea"}]
    calls = []
    monkeypatch.setattr(semantic, "encode_texts", lambda texts, c: calls.append(texts) or vectors[:1])
    embeddings.prepare_lyrics(tmp_path, videos, lyrics, {})
    embeddings.prepare_lyrics(tmp_path, videos, lyrics, {})
    assert calls == [["sea"]]
    index = embeddings.index_for({"runtime": {"work_dir": str(tmp_path)}}, videos)
    scores = index.span_scores(lyrics, 0.5, 1.5)
    assert index.lyric_bonus(scores, index.row("video_00", 0)) > 0 > index.lyric_bonus(scores, 1)
    assert index.span_scores(lyrics, 5, 6) is None
    assert index.row("video_00", 9) is None and index.row("video_00", 10) is None
    assert index.flow_bonus(0, 0, True) > 0 > index.flow_bonus(0, 0, False)
    assert index.near_duplicate(0, 0) and index.flow_bonus(0, None, True) == 0.0
    assert embeddings.build_index(tmp_path / "missing", videos) is None


def test_lyrics_added_after_analysis(tmp_path, monkeypatch):
    from auto_amv.pipeline import inference

    vectors = np.eye(2, 8, dtype=np.float32)
    lyrics = [{"start": 0.0, "end": 2.0, "text": "sea"}]
    assert not embeddings.lyrics_pending(tmp_path, lyrics)
    refs = embeddings.save(tmp_path, "video_00", vectors, semantic.MODEL_ID)
    videos = [{"id": "video_00", "scenes": [{"id": i, "embedding": r} for i, r in enumerate(refs)]}]
    calls = []
    monkeypatch.setattr(semantic, "encode_texts", lambda texts, c: calls.append(texts) or vectors[:1])
    on = {"features": {"semantic": "on"}, "runtime": {"models_dir": str(tmp_path)}}
    embeddings.catch_up_lyrics(tmp_path, videos, lyrics, {"features": {"semantic": "off"}})
    monkeypatch.setattr(inference, "find_model", lambda spec, folders: None)
    embeddings.catch_up_lyrics(tmp_path, videos, lyrics, on, download=False)
    assert not calls and embeddings.lyrics_pending(tmp_path, lyrics)
    monkeypatch.setattr(inference, "find_model", lambda spec, folders: tmp_path)
    embeddings.catch_up_lyrics(tmp_path, videos, lyrics, on, download=False)
    assert calls == [["sea"]] and not embeddings.lyrics_pending(tmp_path, lyrics)

    def broken(texts, c):
        raise RuntimeError("boom")

    monkeypatch.setattr(semantic, "encode_texts", broken)
    embeddings.catch_up_lyrics(tmp_path, videos, [{"text": "sky"}], on)


# --- analyzer ---

@needs_ffmpeg
def test_analyzer_combines_models(clip, models, tmp_path):
    meter = StageMeter(tmp_path / "profile.json")
    with video_analysis.VideoAnalyzer(ON, tmp_path, meter, characters=True) as analyzer:
        analyzer._model("transnet")
        analyzer.prefetch(clip, WINDOW)
        scenes = analyzer.analyze(clip, WINDOW)
    assert [round(s["start_time"]) for s in scenes] == [0, 3, 9]  # the black shot is dropped
    assert [s["has_text"] for s in scenes] == [True, False, False]
    assert models["text_detect"].seen == 15 and models["semantic"].seen == 3
    for s in scenes:
        assert s["scene_method"] == "transnet" and s["text_method"] == "ppocr"
        assert s["caption_source"] == "siglip" and s["static"] and "character_score" in s and "vector" in s
    assert all(m.closed for m in models.values())
    assert {s["name"].split(":")[0] for s in meter.stages} >= {"scenes", "decode", "quality", "captions"}
    assert embeddings.build_index(tmp_path, [{"id": "video_00", "scenes": scenes}]) is not None
    json.dumps(scenes)


@needs_ffmpeg
@pytest.mark.parametrize("options, size", [
    (["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"], (160, 90)),
    (["-vf", "transpose=1", "-c:v", "libx264", "-pix_fmt", "yuv420p"], (90, 160)),
])
def test_analyzer_reads_hevc_and_portrait(clip, models, tmp_path, options, size):
    path = tmp_path / "other.mp4"
    if subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), *options, str(path)],
                      capture_output=True).returncode:
        pytest.skip("encoder is unavailable")
    stream = frame_reader.open_stream(path)
    assert (stream.width, stream.height) == size
    with video_analysis.VideoAnalyzer(ON, tmp_path) as analyzer:
        scenes = analyzer.analyze(path, WINDOW)
    assert [round(s["start_time"]) for s in scenes] == [0, 3, 9]
    assert all(s["caption_source"] == "siglip" and s["text_method"] == "ppocr" for s in scenes)


@needs_ffmpeg
@pytest.mark.parametrize("workers", [1, 3])
def test_analyzer_survives_failing_models(clip, models, tmp_path, workers):
    models.update(transnet=FakeModel(fail), semantic=FakeModel(fail), text_detect=FakeText(broken=True))
    notes = []
    with inference.collect_notes(notes), video_analysis.VideoAnalyzer(
            {**ON, "runtime": {"worker_threads": workers}}, tmp_path) as analyzer:
        scenes = analyzer.analyze(clip, WINDOW)
    assert len(scenes) == 3 and len(notes) == 3
    assert all(s["scene_method"] == "histogram" and s["text_method"] == "rules"
               and s["caption_source"] == "heuristic" for s in scenes)


@needs_ffmpeg
def test_analyzer_without_models_and_decode_fallback(clip, monkeypatch):
    off = {"features": {"transnet": "off", "semantic": "off", "text_detect": "off"}}
    shared = video_analysis.VideoAnalyzer(off).analyze(clip, WINDOW)

    def broken(*a, **k):
        raise frame_reader.DecodeError("no")

    monkeypatch.setattr(video_analysis.VideoAnalyzer, "_shared_pass", broken)
    separate = video_analysis.VideoAnalyzer(off).analyze(clip, WINDOW)
    assert [s["start_time"] for s in shared] == [s["start_time"] for s in separate]
    assert set(shared[0]) == set(separate[0])


@needs_ffmpeg
def test_analyzer_cancel_and_refresh(clip, models, tmp_path):
    with video_analysis.VideoAnalyzer(ON, tmp_path) as analyzer:
        scenes = analyzer.analyze(clip, WINDOW)
        stale = [{**s, "has_text": False, "text_samples": []} for s in scenes]
        assert [s["has_text"] for s in analyzer.refresh_text(clip, stale)] == [True, False, False]
        flag = tmp_path / "cancel"
        flag.touch()
        with cancellation_scope(flag), pytest.raises(JobCancelled):
            analyzer.analyze(clip, WINDOW)


@needs_ffmpeg
def test_tool_keeps_storage_in_job(clip, models, tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    shutil.copy(clip, job / "clip.avi")
    config = {**ON, "runtime": {"work_dir": str(tmp_path / "elsewhere")}}
    scenes = mcp_tools.call_tool("analyze_video", {"job_dir": str(job), "video_path": str(job / "clip.avi"),
                                                   "config": config})
    assert scenes[0]["caption_source"] == "siglip"
    assert (job / "work" / "embeddings" / "video_00.npz").exists() and not (tmp_path / "elsewhere").exists()


@needs_ffmpeg
def test_runner_records_notes(clip, models, tmp_path):
    models["text_detect"] = FakeText(broken=True)
    t = np.arange(22050 * 6) / 22050
    soundfile.write(str(tmp_path / "a.wav"), 0.5 * np.sin(2 * np.pi * 440 * t) * (t % 0.5 < 0.05), 22050)
    config = {**ON, "runtime": {"project_job": True, "analysis_only": True, "enable_gpu": False}}
    work = tmp_path / "job" / "work"
    result = runner.PipelineRunner(config).run([clip, clip], tmp_path / "a.wav", work, tmp_path / "o.mp4",
                                               [tmp_path, clip.parent])
    assert [v["text_method"] for v in result["videos"]] == ["rules", "rules"]
    assert json.loads((work / "analysis_notes.json").read_text(encoding="utf-8"))
    assert (work / "embeddings" / "video_01.npz").exists()


def test_parallel_opening_detection_matches(monkeypatch, tmp_path):
    monkeypatch.setattr(oped, "probe_media", lambda p: {"duration": 1400.0})
    monkeypatch.setattr(oped, "_sample_video", lambda p, *a, **k: {"head": [], "tail": []})
    paths = [tmp_path / f"{i}.mkv" for i in range(3)]
    one = oped.detect_content_windows(paths, {})
    assert oped.detect_content_windows(paths, {"runtime": {"worker_threads": 3}}) == one


def test_standalone_detection_uses_model(clip, models):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    assert scene_detector.detect_scenes(clip, ON)[0]["scene_method"] == "transnet"
    assert models["transnet"].closed
