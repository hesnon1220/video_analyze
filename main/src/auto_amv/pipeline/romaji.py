"""Kana to Hepburn romaji conversion."""
from __future__ import annotations

import unicodedata

_ROWS = (
    ("あいうえお", "a i u e o"),
    ("かきくけこ", "ka ki ku ke ko"),
    ("さしすせそ", "sa shi su se so"),
    ("たちつてと", "ta chi tsu te to"),
    ("なにぬねの", "na ni nu ne no"),
    ("はひふへほ", "ha hi fu he ho"),
    ("まみむめも", "ma mi mu me mo"),
    ("やゆよ", "ya yu yo"),
    ("らりるれろ", "ra ri ru re ro"),
    ("わゐゑをん", "wa i e o n"),
    ("がぎぐげご", "ga gi gu ge go"),
    ("ざじずぜぞ", "za ji zu ze zo"),
    ("だぢづでど", "da ji zu de do"),
    ("ばびぶべぼ", "ba bi bu be bo"),
    ("ぱぴぷぺぽ", "pa pi pu pe po"),
    ("ぁぃぅぇぉ", "a i u e o"),
    ("ゃゅょゎゔゕゖ", "ya yu yo wa vu ka ke"),
)
_SINGLE = {kana: latin for row, latin_row in _ROWS for kana, latin in zip(row, latin_row.split())}
_SINGLE["ヷ"] = "va"
_SINGLE["ヸ"] = "vi"
_SINGLE["ヹ"] = "ve"
_SINGLE["ヺ"] = "vo"

_PAIRS: dict[str, str] = {}
for _kana, _stem in (
    ("き", "ky"), ("し", "sh"), ("ち", "ch"), ("に", "ny"), ("ひ", "hy"), ("み", "my"),
    ("り", "ry"), ("ぎ", "gy"), ("じ", "j"), ("ぢ", "j"), ("び", "by"), ("ぴ", "py"),
):
    for _small, _vowel in zip("ゃゅぇょ", "aueo"):
        _PAIRS[_kana + _small] = _stem + _vowel
_PAIRS.update({
    "いぇ": "ye", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo", "ゔゅ": "vyu",
    "くぁ": "kwa", "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo", "くゎ": "kwa",
    "ぐぁ": "gwa", "ぐぃ": "gwi", "ぐぇ": "gwe", "ぐぉ": "gwo", "ぐゎ": "gwa",
    "すぃ": "si", "ずぃ": "zi",
    "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
    "てぃ": "ti", "てゅ": "tyu", "でぃ": "di", "でゅ": "dyu", "とぅ": "tu", "どぅ": "du",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu",
})
_VOICED = str.maketrans("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ")

_VOWELS = "aiueo"


def _normalize(text: str) -> str:
    out = []
    for char in text:
        if "\uff61" <= char <= "\uff9f":
            out.append(unicodedata.normalize("NFKC", char))
        else:
            out.append(char)
    joined = unicodedata.normalize("NFC", "".join(out)) if "\uff9e" in text or "\uff9f" in text else "".join(out)
    return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in joined)


def _doubled(syllable: str) -> str:
    if not syllable or syllable[0] in _VOWELS or syllable == "n" or not syllable[0].isascii() or not syllable[0].isalpha():
        return ""
    return "t" if syllable.startswith("ch") else syllable[0]


def kana_to_romaji(text: str, following: str = "") -> str:
    """Convert kana to romaji and leave every other character unchanged.

    ``following`` is the reading of the next segment, used when this one ends in っ.
    """
    source = _normalize(str(text or ""))
    out: list[str] = []
    last_kana = False
    previous = ""
    geminate = 0
    i = 0
    while i < len(source):
        char = source[i]
        pair = source[i:i + 2]
        if char == "っ":
            geminate += 1
            i += 1
            continue
        if char == "ー":
            if last_kana and out and out[-1][-1:] in _VOWELS:
                out.append(out[-1][-1])
            else:
                out.append("-")
            i += 1
            continue
        if char in "ゝゞヽヾ" and last_kana and previous in _SINGLE:
            repeated = previous.translate(_VOICED) if char in "ゞヾ" else previous
            out.append(_SINGLE[repeated])
            i += 1
            continue
        previous = char if pair not in _PAIRS else ""
        if pair in _PAIRS:
            syllable, i = _PAIRS[pair], i + 2
        elif char in _SINGLE:
            syllable, i = _SINGLE[char], i + 1
        else:
            geminate = 0
            out.append(char)
            last_kana = False
            i += 1
            continue
        if geminate:
            out.append(_doubled(syllable))
            geminate = 0
        if out and out[-1] == "n" and last_kana and syllable[0] in _VOWELS + "y":
            out[-1] = "n'"
        out.append(syllable)
        last_kana = True
    if geminate and following:
        head = _normalize(following[:2])
        out.append(_doubled(_PAIRS.get(head) or _SINGLE.get(head[:1], "")))
    return "".join(out)
