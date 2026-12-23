from pathlib import Path

from auto_amv.pipeline.lyrics import parse_lyrics, write_ass


def test_parse_json_lyrics(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.json"
    path.write_text(
        '[{"start": 0.0, "end": 2.0, "text": "第一句"}, {"start": 2.0, "end": 4.0, "text": "第二句"}]',
        encoding="utf-8",
    )
    lines = parse_lyrics(path, 8.0)
    assert len(lines) == 2
    assert lines[0]["text"] == "第一句"


def test_parse_karaoke_lrc_joins_syllables(tmp_path: Path) -> None:
    path = tmp_path / "karaoke.lrc"
    path.write_text(
        "[00:17:13]寂[00:17:50]しい[00:19:60]\n[00:20:68]人の心\n@Ruby1=寂,さ[00:00:18]び\n",
        encoding="utf-8",
    )
    lines = parse_lyrics(path, 40.0)
    assert [item["text"] for item in lines] == ["寂しい", "人の心"]
    assert lines[0]["start"] == 17.13
    assert lines[0]["end"] == 19.6
    assert lines[1]["text"] == "人の心"


def test_parse_lrc_fills_end_time(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.lrc"
    path.write_text("[00:00.00]前奏之後\n[00:03.50]第二句\n", encoding="utf-8")
    lines = parse_lyrics(path, 8.0)
    assert lines[0]["end"] == 3.5
    assert lines[1]["text"] == "第二句"


def test_plain_lyrics_align_to_vocal_windows(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.txt"
    path.write_text("第一句\n第二句\n", encoding="utf-8")
    activity = []
    for index in range(40):
        time = index * 0.25
        value = 0.9 if 3.0 <= time <= 8.0 else 0.05
        activity.append({"time": time, "value": value})
    lines = parse_lyrics(path, 10.0, alignment={"vocal_activity": activity})
    assert len(lines) == 2
    assert lines[0]["start"] >= 2.8
    assert lines[1]["start"] >= lines[0]["start"]
    assert lines[-1]["end"] <= 10.0


def test_plain_lyrics_prefer_verse_sections(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.txt"
    path.write_text("第一句\n第二句\n", encoding="utf-8")
    activity = [{"time": index * 0.25, "value": 0.9} for index in range(48)]
    lines = parse_lyrics(
        path,
        12.0,
        alignment={
            "vocal_activity": activity,
            "sections": [
                {"start": 0.0, "end": 3.0, "label": "intro"},
                {"start": 3.0, "end": 9.0, "label": "verse"},
                {"start": 9.0, "end": 12.0, "label": "outro"},
            ],
        },
    )
    assert lines[0]["start"] >= 2.8
    assert lines[-1]["end"] <= 9.2


def test_write_ass_contains_dialogue(tmp_path: Path) -> None:
    output = tmp_path / "lyrics.ass"
    write_ass([{"start": 0, "end": 1.5, "text": "測試"}], output, 1280, 720, "Arial")
    content = output.read_text(encoding="utf-8")
    assert "Dialogue:" in content
    assert "測試" in content
    assert ",56," in content


def test_write_ass_uses_adjustable_size(tmp_path: Path) -> None:
    output = tmp_path / "lyrics.ass"
    write_ass([{"start": 0, "end": 1.5, "text": "測試"}], output, 1280, 720, "Arial", font_size=64, margin=36)
    content = output.read_text(encoding="utf-8")
    assert ",64," in content
    assert ",36,36,36," in content
