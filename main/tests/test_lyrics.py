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


def test_parse_lrc_fills_end_time(tmp_path: Path) -> None:
    path = tmp_path / "lyrics.lrc"
    path.write_text("[00:00.00]前奏之後\n[00:03.50]第二句\n", encoding="utf-8")
    lines = parse_lyrics(path, 8.0)
    assert lines[0]["end"] == 3.5
    assert lines[1]["text"] == "第二句"


def test_write_ass_contains_dialogue(tmp_path: Path) -> None:
    output = tmp_path / "lyrics.ass"
    write_ass([{"start": 0, "end": 1.5, "text": "測試"}], output, 1280, 720, "Arial")
    content = output.read_text(encoding="utf-8")
    assert "Dialogue:" in content
    assert "測試" in content
