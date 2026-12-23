import json
from pathlib import Path

from auto_amv.api.analysis import load_public_analysis


def test_public_analysis_hides_source_paths(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "rhythm.json").write_text(
        json.dumps(
            {
                "bpm": 120,
                "duration": 8,
                "analysis_source": "mix",
                "vocals_isolated": False,
                "beat_source": "librosa",
                "structure_source": "heuristic",
                "sections": [{"start": 0, "end": 8, "label": "verse"}],
            }
        ),
        encoding="utf-8",
    )
    (work / "edit_decision.json").write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "index": 0,
                        "timeline_start": 0,
                        "timeline_end": 2,
                        "video_id": "video_00",
                        "video_path": "F:/secret/clip.mp4",
                        "scene_id": 1,
                        "section": "verse",
                        "caption": "中景，平穩，動作小",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (work / "scenes.json").write_text(
        json.dumps(
            [
                {
                    "id": "video_00",
                    "path": "F:/secret/clip.mp4",
                    "scenes": [
                        {
                            "id": 0,
                            "start_time": 0,
                            "end_time": 2,
                            "character_method": "center",
                            "scene_method": "histogram",
                            "caption_source": "heuristic",
                            "caption": "中景，平穩，動作小",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    payload = load_public_analysis(tmp_path)
    assert payload is not None
    dumped = json.dumps(payload)
    assert "F:/secret" not in dumped
    assert payload["clips"][0]["video_id"] == "video_00"
    assert payload["videos"][0]["character_method"] == "center"
    assert payload["videos"][0]["scene_method"] == "histogram"
    assert payload["beat_source"] == "librosa"
    assert payload["structure_source"] == "heuristic"
    assert payload["sections"][0]["label"] == "verse"
    assert payload["scenes"][0]["caption"] == "中景，平穩，動作小"
    assert payload["clips"][0]["section"] == "verse"
