import pytest

from auto_amv.pipeline import auto_lyrics_annotation as annotation
from auto_amv.pipeline.romaji import kana_to_romaji


@pytest.mark.parametrize("kana,expected", [
    ("あいうえお", "aiueo"),
    ("かきくけこさしすせそ", "kakikukekosashisuseso"),
    ("たちつてとなにぬねの", "tachitsutetonaninuneno"),
    ("はひふへほまみむめも", "hahifuhehomamimumemo"),
    ("やゆよらりるれろわをん", "yayuyorarirurerowaon"),
    ("がざだばぱ", "gazadabapa"),
    ("カタカナ", "katakana"),
    ("ｶﾞｷﾞ", "gagi"),
    ("きゃしゅちょじゃ", "kyashuchoja"),
    ("きって", "kitte"),
    ("まっちゃ", "matcha"),
    ("ざっし", "zasshi"),
    ("あっ", "a"),
    ("しんぶん", "shinbun"),
    ("きんえん", "kin'en"),
    ("こんや", "kon'ya"),
    ("コーヒー", "koohii"),
    ("とうきょう", "toukyou"),
    ("ティファ", "tifa"),
    ("ウィシェジェチェ", "wishejeche"),
    ("ヴァイオリン", "vaiorin"),
    ("デュトゥ", "dyutu"),
    ("ふぅ", "fuu"),
    ("いすゞ", "isuzu"),
    ("ABCあ1!", "ABCa1!"),
    ("", ""),
])
def test_kana_to_romaji(kana, expected):
    assert kana_to_romaji(kana) == expected


def test_every_basic_kana_is_converted():
    for code in range(0x3041, 0x3097):
        kana = chr(code)
        assert kana_to_romaji(kana).isascii(), kana


def test_trailing_sokuon_uses_next_segment():
    assert kana_to_romaji("なっ", "て") == "nat"
    assert kana_to_romaji("いっ", "ちょ") == "it"
    assert kana_to_romaji("あっ", "あ") == "a"


def test_annotation_with_dictionary_and_split_sokuon():
    pytest.importorskip("sudachipy")
    line = {"text": "聖戦になって", "start": 0, "end": 2}
    words = annotation.annotate([line], "ja", "romaji", {"聖戦": "バトル"})[0]["words"]
    assert words[0]["reading"] == "batoru"
    assert "".join(w["reading"] for w in words).endswith("natte")
    hira = annotation.annotate([line], "ja", "hiragana", {"聖戦": "バトル"})[0]["words"]
    assert hira[0]["reading"] == "バトル"


def test_unknown_kanji_context_gets_reading():
    pytest.importorskip("sudachipy")
    words = annotation.annotate([{"text": "火柱に溶る", "start": 0, "end": 2}], "ja", "romaji")[0]["words"]
    assert all(w["reading"].isascii() for w in words)


def test_annotation_without_sudachi(monkeypatch):
    monkeypatch.setattr(annotation, "_sudachi", lambda: None)
    annotation.japanese_reading.cache_clear()
    try:
        words = annotation.annotate([{"text": "カタカナ世界", "start": 0, "end": 2}], "ja", "romaji")[0]["words"]
        assert "".join(w["text"] for w in words) == "カタカナ世界"
        assert words[0]["reading"] == "katakana"
    finally:
        annotation.japanese_reading.cache_clear()
