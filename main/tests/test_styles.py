import pytest

from auto_amv.pipeline.styles import apply_style, normalize_style


def test_normalize_style_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        normalize_style("cinematic-hack")


def test_apply_style_sets_fast_cut_defaults() -> None:
    config = apply_style({"rhythm": {}, "editing": {}}, "fast")
    assert config["rhythm"]["beats_per_cut"] == 2
    assert config["editing"]["max_clip_length"] == 2.0
