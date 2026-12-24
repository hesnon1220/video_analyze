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
    assert slow_song["editing"]["hold_beats"] == 7
    assert slow_song["editing"]["hold_target_sec"] == round(7 * (60.0 / 92.29), 3)
    lyrical = refine_style_from_song(
        apply_style({"rhythm": {}, "editing": {}}, "lyrical"),
        {"bpm": 95.7, "duration": 100.0, "sections": [{"start": 0.0, "end": 40.0, "label": "chorus"}]},
    )
    assert lyrical["editing"]["insert_mode"] == "rare"
    assert lyrical["editing"]["hold_beats"] >= 6
    assert lyrical["rhythm"]["edit_pace"]["insert_beats"] == 2
    locked = apply_style({"rhythm": {}, "editing": {}}, "lyrical")
    locked["editing"]["holds_locked"] = True
    locked["editing"]["hold_min_sec"] = 3.0
    locked["editing"]["hold_target_sec"] = 4.0
    locked["editing"]["hold_max_sec"] = 5.0
    locked = refine_style_from_song(locked, {"bpm": 95.7, "duration": 80.0, "beat_times": [0.627, 1.254, 1.881]})
    assert locked["editing"]["hold_target_sec"] == round(locked["editing"]["hold_beats"] * (1.254 - 0.627), 3)
