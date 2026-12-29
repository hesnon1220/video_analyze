from __future__ import annotations

import json
import shutil
import subprocess
import time

import pytest

from auto_amv.pipeline import composer
from auto_amv.pipeline.lyric_data import distribute_words
from auto_amv.pipeline.subtitles import DEFAULTS, display_events, layout_events, write_styled_ass
from test_projects import analyzed, env, media  # noqa: F401


LINES = [
    {"start": 1.0, "end": 3.5, "text": "白い世界"},
    {"start": 4.0, "end": 5.5, "text": "第二句"},
    {"start": 5.5, "end": 7.5, "text": "第三句"},
]


def settings(**values):
    return {**DEFAULTS, **values}


def test_single_early_subtitles_never_overlap():
    lines = [dict(line) for line in LINES]
    events = display_events(lines, settings(early=True))
    assert len(events) == 3
    for previous, following in zip(events, events[1:]):
        assert previous["end"] <= following["start"]
    assert all(event["fade"] > 0 for event in events)
    assert lines == LINES
    restored = display_events(lines, settings(early=False))
    assert [(e["start"], e["end"]) for e in restored] == [(l["start"], l["end"]) for l in LINES]


def test_double_subtitles_overlap_and_start_is_clamped():
    events = display_events(LINES, settings(layout="double", early=True))
    assert [e["row"] for e in events] == [0, 1, 0]
    assert events[0]["start"] == 0
    assert events[1]["start"] < events[0]["end"]
    assert events[0]["end"] <= events[2]["start"]


def test_clamped_single_lines_keep_order():
    lines = [
        {"start": 0.2, "end": 1.0, "text": "a"},
        {"start": 1.0, "end": 2.0, "text": "b"},
        {"start": 2.0, "end": 3.0, "text": "c"},
    ]
    events = display_events(lines, settings(early=True))
    assert [e["index"] for e in events] == [0, 1, 2]
    for previous, following in zip(events, events[1:]):
        assert previous["end"] <= following["start"]


@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080), (3840, 2160), (1080, 1920)])
def test_font_scales_with_short_side(width, height):
    event = layout_events(LINES, settings(size=128), width, height)[0]
    assert event["size"] == pytest.approx(128 * min(width, height) / 1080, abs=0.01)


def test_rows_and_alignment_are_independent(tmp_path):
    from auto_amv.pipeline.subtitles import validate_settings

    rows = [
        {"x": None, "y": 0.2, "align": "left"},
        {"x": None, "y": 0.7, "align": "right"},
    ]
    s = settings(**validate_settings({"layout": "double", "rows": rows}))
    events = layout_events(LINES, s, 1920, 1080)
    assert [e["align"] for e in events] == ["left", "right", "left"]
    assert [e["y"] for e in events] == [0.2, 0.7, 0.2]
    assert events[0]["x"] < 0.5 < events[1]["x"]
    assert events[0]["anchor_x"] == pytest.approx(0.025)
    assert events[1]["anchor_x"] == pytest.approx(0.975)

    bilingual = [dict(LINES[0], translation="翻譯")]
    event = layout_events(bilingual, {**s, "layout": "bilingual"}, 1920, 1080)[0]
    assert event["y"] == 0.2
    assert event["translation_y"] == 0.7
    assert event["translation_align"] == "right"

    center = layout_events(LINES, settings(align="center"), 1920, 1080)
    assert all(e["x"] == 0.5 for e in center)
    with pytest.raises(ValueError):
        validate_settings({"align": "diagonal"})
    with pytest.raises(ValueError):
        validate_settings({"rows": [{"x": 2}, {}]})


def test_ruby_is_placed_over_corresponding_kanji(tmp_path):
    line = {
        "start": 0,
        "end": 3,
        "text": "「落ち着かない距離が」",
        "words": [
            {"text": "「落ち着か", "reading": "おちつか", "start": 0, "end": 1},
            {"text": "ない", "reading": "", "start": 1, "end": 1.5},
            {"text": "距離", "reading": "きょり", "start": 1.5, "end": 2},
            {"text": "が」", "reading": "", "start": 2, "end": 3},
        ],
    }
    s = settings(annotation="hiragana", font="Noto Sans CJK JP")
    event = layout_events([line], s, 1920, 1080)[0]
    text = event["lines"][0]
    assert [(text[p["start"]:p["end"]], p["text"]) for p in event["ruby_parts"]] == [
        ("落", "お"),
        ("着", "つ"),
        ("距離", "きょり"),
    ]
    ass = write_styled_ass([line], tmp_path / "ruby.ass", 1920, 1080, s).read_text(encoding="utf-8")
    ruby = [row for row in ass.splitlines() if row.startswith("Dialogue: 2,")]
    assert len(ruby) == 3
    assert "おちつか きょり" not in ass

    event = layout_events([line], {**s, "size": 200}, 1080, 1920)[0]
    assert len(event["lines"]) > 1
    assert "".join(p["text"] for p in event["ruby_parts"]) == "おつきょり"


def test_karaoke_keeps_sung_time(tmp_path):
    line = dict(LINES[0])
    line["words"] = distribute_words(line["text"], line["start"], line["end"])
    path = write_styled_ass([line], tmp_path / "a.ass", 1920, 1080, settings(early=True, karaoke=True))
    text = path.read_text(encoding="utf-8")
    assert "{\\k100}" in text
    assert "\\kf" in text
    assert "\\fad(" in text


def test_subtitle_api_persistence_and_deletion(env, media):
    client = env["client"]
    project_id, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{project_id}/subtitles"
    initial = client.get(url)
    assert initial.status_code == 200, initial.text
    data = initial.json()
    assert data["settings"]["size"] == 72

    saved = client.put(url, json={
        "settings": {"size": 128, "margin": 100, "layout": "double", "early": True},
        "lyrics": LINES,
        "version": data["version"],
    })
    assert saved.status_code == 200, saved.text
    current = saved.json()

    conflict = client.put(url, json={"settings": {"size": 80}, "version": data["version"]})
    assert conflict.status_code == 409

    patched = client.patch(f"/api/projects/{project_id}", json={
        "settings": {"params": {"render": {"container": "mkv", "subtitle_output": "embed"}}}
    })
    assert patched.status_code == 200, patched.text
    output = client.get(f"/api/projects/{project_id}/output-settings").json()["render"]
    assert output["subtitle_output"] == "embed"

    loaded = client.get(url).json()
    assert loaded["settings"]["size"] == 128
    assert loaded["settings"]["layout"] == "double"
    assert [line["text"] for line in loaded["lyrics"]] == [line["text"] for line in LINES]

    blocked = client.post(f"/api/projects/{project_id}/status", json={"status": "completed"})
    assert blocked.status_code == 409

    for fmt in ("ass", "srt", "lrc"):
        download = client.get(f"{url}/download", params={"format": fmt})
        assert download.status_code == 200, download.text
        assert "白い世界" in download.text

    imported = client.post(f"{url}/import", json={
        "filename": "a.srt",
        "content": "1\n00:00:01,000 --> 00:00:02,000\n匯入歌詞\n",
    })
    assert imported.status_code == 200, imported.text
    assert imported.json()["lyrics"][0]["text"] == "匯入歌詞"

    deleted = client.put(url, json={"lyrics": [], "version": loaded["version"]})
    assert deleted.status_code == 200, deleted.text
    assert client.get(url).json()["lyrics"] == []

    changed = client.patch(f"/api/projects/{project_id}", json={
        "settings": {"params": {"render": {"container": "mp4"}}}
    })
    assert changed.status_code == 200, changed.text
    assert client.get(f"/api/projects/{project_id}/output-settings").json()["render"]["subtitle_output"] == "none"


def test_generated_subtitles_apply_and_undo(env, media, monkeypatch):
    from auto_amv.pipeline import auto_lyrics

    client = env["client"]
    project_id, job_id, directory = analyzed(env, media)
    url = f"/api/projects/{project_id}/subtitles"
    locked = {"start": 4.0, "end": 5.5, "text": "保留這句", "locked": True}
    assert client.put(url, json={"lyrics": [locked]}).status_code == 200

    def fake(audio_path, work_dir, duration, config, **kwargs):
        kwargs["progress"](50, "辨識中")
        return {"lyrics": [dict(line, source="web") for line in LINES], "source": "web", "warnings": []}

    monkeypatch.setattr(auto_lyrics, "generate_lyrics", fake)
    started = client.post(f"{url}/generate", json={"mode": "auto"})
    assert started.status_code == 200, started.text
    for _ in range(100):
        task = client.get(f"{url}/task").json()
        if task.get("status") != "running":
            break
        time.sleep(0.05)
    assert task["status"] == "succeeded", task
    assert client.get(url).json()["lyrics"][0]["text"] == "保留這句"

    applied = client.post(f"{url}/apply", json={})
    assert applied.status_code == 200, applied.text
    assert [line["text"] for line in applied.json()["lyrics"]] == ["白い世界", "保留這句", "第三句"]

    undone = client.post(f"{url}/undo")
    assert undone.status_code == 200, undone.text
    assert [line["text"] for line in undone.json()["lyrics"]] == ["保留這句"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
@pytest.mark.parametrize("mode", ["burn", "embed", "none"])
def test_mkv_subtitle_output(tmp_path, mode):
    source = tmp_path / "source.mp4"
    audio = tmp_path / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=3:r=24",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", str(audio)],
        check=True, capture_output=True,
    )
    plan = {"clips": [{
        "index": 0, "video_path": str(source), "timeline_start": 0.0, "timeline_end": 2.0,
        "source_start": 0.0, "source_duration": 2.0, "window_start": 0.0, "window_end": 3.0,
        "transition": "cut",
    }]}
    config = {
        "render": {
            "container": "mkv", "video_codec": "libx264", "audio_codec": "aac",
            "width": 320, "height": 180, "fps": "24", "preset": "ultrafast",
            "subtitle_output": mode,
        },
        "subtitles": settings(language="ja", size=128),
    }
    output = tmp_path / "film.mkv"
    composer.render_edit(plan, audio, tmp_path / "render", output, config, [tmp_path],
                         lyrics=[{"start": 0.0, "end": 2.0, "text": "SUBTITLE"}])

    def streams(path):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
            check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)["streams"]

    subtitles = [s for s in streams(output) if s["codec_type"] == "subtitle"]
    if mode == "embed":
        assert len(subtitles) == 1
        assert subtitles[0]["codec_name"] == "ass"
        assert subtitles[0]["tags"]["language"] == "jpn"
    else:
        assert subtitles == []

    frame = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "1", "-i", str(output), "-map", "0:v:0",
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        check=True, capture_output=True,
    ).stdout
    if mode == "burn":
        assert max(frame) > 100
    else:
        assert max(frame) < 30

    if mode == "burn":
        config["render"]["subtitle_output"] = "embed"
        composer.rewrite_subtitles(
            tmp_path / "render", output, audio,
            [{"start": 0.0, "end": 2.0, "text": "SUBTITLE"}],
            config, 56, 48, False,
        )
        assert len([s for s in streams(output) if s["codec_type"] == "subtitle"]) == 1
