import json

import numpy as np
import pytest

from auto_amv.pipeline import text_detect as td


def box(x=0.4, y=0.3, w=0.1, h=0.04, area=None):
    return [x, y, x + w, y + h, h, w * h if area is None else area]


def test_sample_times_grow_with_length():
    assert len(td.sample_times(10, 13)) == 5
    assert len(td.sample_times(0, 20)) == 10
    assert len(td.sample_times(0, 600)) == 15
    assert all(10 < t < 13 for t in td.sample_times(10, 13))


@pytest.mark.parametrize("text,conf,det,height,expected", [
    ("abc", 0.75, 0.5, 0.05, True), ("abc", 0.7, 0.9, 0.05, False), ("abcd", 0.66, 0.86, 0.05, True),
    ("abcd", 0.66, 0.8, 0.05, False), ("出口", 0.86, 0.5, 0.05, True), ("出口", 0.8, 0.9, 0.05, False),
    ("駅", 0.96, 0.9, 0.12, True), ("駅", 0.96, 0.9, 0.05, False), ("---", 0.99, 0.99, 0.2, False),
    ("abcdef", 0.99, 0.99, 0.9, False)])
def test_confirmation(text, conf, det, height, expected):
    assert td.confirmed(text, conf, det, height) is expected


@pytest.mark.parametrize("sample,expected", [
    ({}, 0.0),
    ({"boxes": [box()]}, td.SCORE_SMALL),
    ({"boxes": [box(h=0.07)]}, td.SCORE_AVOID),
    ({"boxes": [box(w=0.2, h=0.05), box(y=0.5, w=0.2, h=0.05)]}, td.SCORE_AVOID),
    ({"boxes": [box(x=0.1 * i, w=0.03, h=0.03) for i in range(4)]}, td.SCORE_AVOID),
    ({"boxes": [box(w=0.3, h=0.03)]}, td.SCORE_AVOID),
    ({"boxes": [box(y=0.85)]}, td.SCORE_AVOID),
    ({"boxes": [box(h=0.12)]}, td.SCORE_STRONG),
    ({"boxes": [box(w=0.5, h=0.08)]}, td.SCORE_STRONG),
    ({"boxes": [box()], "credit": True}, td.SCORE_STRONG),
])
def test_judge(sample, expected):
    assert td.judge(sample) == expected


def test_moved_subtitles_change_the_band():
    assert td.subtitle_bands({}) == (td.DEFAULT_BAND,)
    assert td.subtitle_bands({"subtitles": {"size": 72, "margin": 72, "align": "center"}}) == (td.DEFAULT_BAND,)
    bands = td.subtitle_bands({"subtitles": {"x": 0.5, "y": 0.32}})
    assert td.judge({"boxes": [box()]}, bands) == td.SCORE_AVOID
    assert td.judge({"boxes": [box(y=0.85)]}, bands) == td.SCORE_SMALL
    assert len(td.subtitle_bands({"subtitles": {"layout": "bilingual"}})) == 2


def test_summary_and_lookup():
    mild, strong = {"boxes": [box(h=0.08)]}, {"boxes": [box(h=0.2)]}

    def samples(*hits):
        return [td.make_sample(float(i), hits[i] if i < len(hits) else {}) for i in range(5)]

    one = td.summarize(samples({}, {}, mild))
    assert not one["has_text"] and one["text_score"] == td.SCORE_AVOID and one["text_method"] == "ppocr"
    assert td.window_has_text(one["text_samples"], 1.8, 0.5)
    assert not td.window_has_text(one["text_samples"], 0.0, 1.0)
    assert not td.window_has_text(one["text_samples"], 3.0, 1.0)
    assert td.summarize(samples(mild, mild))["has_text"]
    assert td.summarize(samples(strong))["has_text"]
    assert not td.summarize([])["has_text"]


def test_corner_watermark_is_ignored():
    mark, other = box(0.85, 0.05, 0.1, 0.07), box(0.3, 0.4, 0.3, 0.2)
    scenes = [[td.make_sample(0.0, {"boxes": [mark]})] for _ in range(20)]
    scenes[3] = [td.make_sample(0.0, {"boxes": [mark, other]})]
    assert td.drop_watermarks(scenes) == 1
    assert "boxes" not in scenes[0][0] and scenes[3][0]["boxes"] == [other]
    rare = [[td.make_sample(0.0, {"boxes": [mark]} if i < 3 else {})] for i in range(20)]
    assert td.drop_watermarks(rare) == 0


def test_boxes_from_probability_map():
    prob = np.zeros((448, 800), np.float32)
    prob[100:120, 200:400] = 0.9
    prob[300:320, 100:200] = 0.3  # too faint
    (found,) = td.find_boxes(prob)
    assert 0.2 < found["rect"][0] < 0.25 and 0.5 < found["rect"][2] < 0.55
    assert 20 / 448 < found["height"] < 50 / 448


def test_ctc_and_charset(tmp_path):
    path = tmp_path / "rec.yml"
    path.write_text("PostProcess:\n  character_dict:\n  - a\n  - '1'\n", encoding="utf-8")
    charset = td.load_charset(path)
    assert charset == ["", "a", "1", " "]
    out = np.eye(4, dtype=np.float32)[[1, 1, 0, 1, 2]]
    assert td.ctc_decode(out, charset) == ("aa1", 1.0)
    assert td.ctc_decode(np.eye(4, dtype=np.float32)[[0, 0]], charset) == ("", 0.0)


class Fake:
    device = "cpu"

    def __init__(self, fn):
        self.fn = fn

    def run(self, x, check=None):
        return np.stack([self.fn(item) for item in x])

    def close(self):
        pass


def test_scan_keeps_geometry_only():
    charset = ["", *"director"]

    def detect(_):
        prob = np.zeros((1, 448, 800), np.float32)
        prob[0, 200:240, 200:500] = 0.9
        return prob

    def read(_):
        return np.eye(len(charset), dtype=np.float32)[[i for c in range(1, 9) for i in (c, 0)]]

    detector = td.TextDetector(Fake(detect), Fake(read), charset)
    (result,) = detector.scan([np.full((360, 640, 3), 120, np.uint8)])
    assert len(result["boxes"]) == 1 and result["credit"]
    assert "director" not in json.dumps(result)
    assert detector.scan([]) == []
