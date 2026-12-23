import pytest

from auto_amv.pipeline.styles import apply_style, normalize_style


def test_normalize_style_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        normalize_style("cinematic-hack")


def test_apply_style_sets_fast_cut_defaults() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "fast")
    assert config["rhythm"]["beats_per_cut"] == 2
    assert config["editing"]["max_clip_length"] == 2.0


def test_character_style_raises_character_weight() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "character")
    assert config["editing"]["character_weight"] > config["editing"]["visual_weight"]


def test_dense_style_allows_sub_second_clips() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "dense")
    assert config["editing"]["min_clip_length"] < 1.0
    assert config["rhythm"]["beats_per_cut"] == 2
