import pytest

from auto_amv.pipeline.styles import apply_style, normalize_style, refine_style_from_song


def test_normalize_style_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        normalize_style("cinematic-hack")


def test_apply_style_sets_fast_cut_defaults() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "fast")
    assert config["rhythm"]["beats_per_cut"] == 0
    assert config["editing"]["max_clip_length"] == 8.0
    assert config["editing"]["insert_mode"] == "energy"


def test_character_style_raises_character_weight() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "character")
    assert config["editing"]["character_weight"] > config["editing"]["visual_weight"]


def test_dense_style_allows_sub_second_clips() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "dense")
    assert config["editing"]["hold_min_sec"] >= 3.0
    assert config["editing"]["insert_beats"] == 2
    assert config["rhythm"]["beats_per_cut"] == 0


def test_refine_style_follows_song_pace() -> None:
    balanced = apply_style({"rhythm": {}, "editing": {}}, "balanced")
    fast_song = refine_style_from_song(
        balanced,
        {
            "bpm": 143.6,
            "duration": 100.0,
            "sections": [{"start": 20.0, "end": 55.0, "label": "chorus"}],
        },
    )
    assert fast_song["editing"]["insert_mode"] == "energy"
    assert fast_song["rhythm"]["edit_pace"]["two_beats_sec"] == round(120.0 / 143.6, 3)
    slow_song = refine_style_from_song(
        balanced,
        {"bpm": 92.29, "duration": 100.0, "sections": [{"start": 0.0, "end": 20.0, "label": "verse"}]},
    )
    assert slow_song["editing"]["hold_target_sec"] == 4.5
