from pathlib import Path

import cv2
import numpy as np

from auto_amv.pipeline.capabilities import detect_capabilities
from auto_amv.pipeline.detection import score_character_frame, score_characters
from auto_amv.pipeline.stems import isolate_vocals


def test_center_character_score_prefers_detailed_center() -> None:
    plain = np.zeros((120, 160, 3), dtype=np.uint8)
    detailed = plain.copy()
    detailed[20:100, 40:120] = (40, 180, 240)
    cv2.rectangle(detailed, (50, 30), (110, 90), (255, 255, 255), 2)
    assert score_character_frame(detailed) > score_character_frame(plain)


def test_score_characters_falls_back_without_yolo(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (160, 120))
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[20:100, 40:120] = (30, 160, 220)
    for _ in range(16):
        writer.write(frame)
    writer.release()

    scenes = [{"id": 0, "start_time": 0.0, "end_time": 2.0, "duration": 2.0}]
    scored = score_characters(
        video_path,
        scenes,
        {"runtime": {"enable_yolo": True, "models_dir": str(tmp_path / "missing-models")}},
    )
    assert scored[0]["character_method"] == "center"
    assert scored[0]["character_score"] > 0


def test_isolate_vocals_disabled_returns_none(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    assert isolate_vocals(audio, tmp_path / "work", enabled=False) is None


def test_capabilities_report_optional_tools(tmp_path: Path) -> None:
    payload = detect_capabilities(tmp_path)
    assert payload["character_fallback"] is True
    assert payload["vocal_band"] is True
    assert "yolo" in payload
    assert "demucs" in payload
    assert payload["shot_caption_fallback"] is True
    assert payload["structure_fallback"] is True
    assert "transnet" in payload
    assert "beat_this" in payload
    assert "songformer" in payload
