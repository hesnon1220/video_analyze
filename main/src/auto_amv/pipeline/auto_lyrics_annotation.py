from __future__ import annotations

import re
import unicodedata
from copy import deepcopy
from functools import lru_cache
from threading import RLock

from auto_amv.pipeline.auto_lyrics_web import number
from auto_amv.pipeline.romaji import kana_to_romaji

_lock = RLock()
HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆"
KANA = r"\u3040-\u309f\u30a0-\u30ff"
TOKEN = re.compile(
    rf"[{HAN}]+|[{KANA}]+|[A-Za-z0-9\u00c0-\u024f]+(?:['’][A-Za-z]+)?|\s+|.",
    re.S,
)


def has_han(text: str) -> bool:
    return bool(re.search(f"[{HAN}]", text))


def has_kana(text: str) -> bool:
    return bool(re.search(f"[{KANA}]", text))


def normalize_language(language: str | None) -> str:
    value = str(language or "auto").strip().lower().replace("_", "-")
    aliases = {"japanese": "ja", "jp": "ja", "jpn": "ja", "chinese": "zh", "cmn": "zh", "english": "en", "korean": "ko"}
    if value in aliases:
        return aliases[value]
    if value.startswith("zh-"):
        return "zh"
    return value.split("-")[0] if value else "auto"


def detect_language(text: str) -> str:
    if has_kana(text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if has_han(text):
        return "zh"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return "auto"


def basic_tokens(text: str) -> list[str]:
    result: list[str] = []
    for match in TOKEN.finditer(text):
        token = match.group()
        if re.fullmatch(f"[{HAN}]+", token):
            # Individual characters give karaoke rendering useful timing.
            result.extend(token)
        else:
            result.append(token)
    return attach_separators(result)


def attach_separators(tokens: list[str]) -> list[str]:
    result: list[str] = []
    pending = ""
    for token in tokens:
        if not token:
            continue
        separator = not any(c.isalnum() for c in token)
        if separator:
            if result:
                result[-1] += token
            else:
                pending += token
        else:
            result.append(pending + token)
            pending = ""
    if pending:
        if result:
            result[-1] += pending
        else:
            result.append(pending)
    return result


@lru_cache(maxsize=1)
def _sudachi():
    try:
        from sudachipy import Dictionary, SplitMode

        dictionary = Dictionary(dict="core")
        tokenizer = dictionary.tokenizer() if hasattr(dictionary, "tokenizer") else dictionary.create()
        return dictionary, tokenizer, SplitMode.C
    except Exception:
        return None


def hiragana(text: str) -> str:
    try:
        import jaconv

        return jaconv.kata2hira(text)
    except ImportError:
        return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in text)


def romaji(text: str, following: str = "") -> str:
    return kana_to_romaji(text, following)


@lru_cache(maxsize=512)
def _guess_kanji_reading(kanji: str) -> str:
    """Recover a reading for a lone kanji that Sudachi left unread in context."""
    sudachi = _sudachi()
    if not sudachi or len(kanji) != 1 or not has_han(kanji):
        return ""
    for suffix in ("", "い", "う", "く", "る", "す", "む", "ける", "める", "える", "れる"):
        with _lock:
            morphemes = list(sudachi[1].tokenize(kanji + suffix, sudachi[2]))
        if len(morphemes) != 1:
            continue
        reading = hiragana(morphemes[0].reading_form() or "")
        if reading and not has_han(reading) and reading.endswith(suffix) and len(reading) > len(suffix):
            return reading[:len(reading) - len(suffix)]
    return ""


@lru_cache(maxsize=2048)
def japanese_reading(text: str) -> str:
    sudachi = _sudachi()
    if sudachi:
        with _lock:
            morphemes = list(sudachi[1].tokenize(text, sudachi[2]))
        parts = []
        for morpheme in morphemes:
            reading = morpheme.reading_form()
            surface = morpheme.surface()
            if not reading or reading == "*":
                reading = surface
            parts.append(hiragana(reading))
        result = "".join(parts)
        if result:
            return result
    return hiragana(text)


def _japanese_segments(text: str, reading_dict: dict) -> list[tuple[str, str]]:
    """Return surface segments and their readings, preserving every character."""
    sudachi = _sudachi()
    raw: list[tuple[str, str]] = []
    if sudachi:
        with _lock:
            morphemes = list(sudachi[1].tokenize(text, sudachi[2]))
        cursor = 0
        for morpheme in morphemes:
            begin, end = morpheme.begin(), morpheme.end()
            if begin > cursor:
                gap = text[cursor:begin]
                raw.append((gap, ""))
            surface = text[begin:end]
            reading = morpheme.reading_form()
            reading = hiragana(reading if reading and reading != "*" else surface)
            raw.append((surface, reading))
            cursor = end
        if cursor < len(text):
            raw.append((text[cursor:], ""))
    else:
        raw = [(token, japanese_reading(token)) for token in basic_tokens(text)]

    result: list[tuple[str, str]] = []
    for surface, reading in raw:
        # Separate okurigana so furigana sits only above the kanji: 白い -> 白(しろ) + い.
        match = re.fullmatch(rf"([{KANA}]*)([{HAN}]+)([{KANA}]*)", surface)
        if match and (match.group(1) or match.group(3)):
            prefix, core, suffix = match.groups()
            hp, hs = hiragana(prefix), hiragana(suffix)
            if reading.startswith(hp) and reading.endswith(hs) and len(reading) > len(hp) + len(hs):
                middle = reading[len(hp):len(reading) - len(hs) if hs else len(reading)]
                if prefix:
                    result.append((prefix, hp))
                result.append((core, middle))
                if suffix:
                    result.append((suffix, hs))
                continue
        result.append((surface, reading))

    separated: list[tuple[str, str]] = []
    from auto_amv.pipeline.subtitles import split_ruby

    for surface, reading in result:
        if has_han(surface) and has_kana(surface):
            parts = split_ruby(surface, reading, "hiragana")
            if parts and all(re.fullmatch(f"[{HAN}]+", surface[a:b]) for a, b, _ in parts):
                cursor = 0
                for a, b, part in parts:
                    if a > cursor:
                        separated.append((surface[cursor:a], hiragana(surface[cursor:a])))
                    separated.append((surface[a:b], part))
                    cursor = b
                if cursor < len(surface):
                    separated.append((surface[cursor:], hiragana(surface[cursor:])))
                continue
        separated.append((surface, reading))
    return separated


_INITIALS = {
    "zh": "ㄓ", "ch": "ㄔ", "sh": "ㄕ", "b": "ㄅ", "p": "ㄆ", "m": "ㄇ", "f": "ㄈ",
    "d": "ㄉ", "t": "ㄊ", "n": "ㄋ", "l": "ㄌ", "g": "ㄍ", "k": "ㄎ", "h": "ㄏ",
    "j": "ㄐ", "q": "ㄑ", "x": "ㄒ", "r": "ㄖ", "z": "ㄗ", "c": "ㄘ", "s": "ㄙ",
}
_FINALS = {
    "": "", "a": "ㄚ", "o": "ㄛ", "e": "ㄜ", "ê": "ㄝ", "ai": "ㄞ", "ei": "ㄟ",
    "ao": "ㄠ", "ou": "ㄡ", "an": "ㄢ", "en": "ㄣ", "ang": "ㄤ", "eng": "ㄥ",
    "er": "ㄦ", "i": "ㄧ", "ia": "ㄧㄚ", "ie": "ㄧㄝ", "iao": "ㄧㄠ", "iu": "ㄧㄡ",
    "iou": "ㄧㄡ", "ian": "ㄧㄢ", "in": "ㄧㄣ", "iang": "ㄧㄤ", "ing": "ㄧㄥ",
    "u": "ㄨ", "ua": "ㄨㄚ", "uo": "ㄨㄛ", "uai": "ㄨㄞ", "ui": "ㄨㄟ", "uei": "ㄨㄟ",
    "uan": "ㄨㄢ", "un": "ㄨㄣ", "uen": "ㄨㄣ", "uang": "ㄨㄤ", "ueng": "ㄨㄥ",
    "ong": "ㄨㄥ", "v": "ㄩ", "ve": "ㄩㄝ", "van": "ㄩㄢ", "vn": "ㄩㄣ",
    "iong": "ㄩㄥ", "io": "ㄧㄛ",
}


def pinyin_to_zhuyin(value: str) -> str:
    result = []
    for syllable in str(value).split():
        decomposed = unicodedata.normalize("NFD", syllable.lower())
        tone = ""
        chars = []
        for c in decomposed:
            if c in "\u0304\u0301\u030c\u0300":
                tone = {"\u0304": "", "\u0301": "ˊ", "\u030c": "ˇ", "\u0300": "ˋ"}[c]
            elif c == "\u0308" and chars and chars[-1] == "u":
                chars[-1] = "v"
            else:
                chars.append(c)
        s = "".join(chars).replace("u:", "v").replace("ü", "v")
        if s and s[-1] in "012345":
            tone = {"1": "", "2": "ˊ", "3": "ˇ", "4": "ˋ", "0": "˙", "5": "˙"}[s[-1]]
            s = s[:-1]
        if not s:
            continue
        if s.startswith("y"):
            rest = s[1:]
            if s in {"yi", "ya", "ye", "yao", "you", "yan", "yin", "yang", "ying", "yo"}:
                s = {"yi": "i", "yin": "in", "ying": "ing", "you": "iu"}.get(s, "i" + rest)
            elif s.startswith("yu"):
                s = "v" + s[2:]
            elif s == "yong":
                s = "iong"
        elif s.startswith("w"):
            rest = s[1:]
            s = {"wu": "u", "wei": "ui", "wen": "un"}.get(s, "u" + rest)
        initial = ""
        for candidate in sorted(_INITIALS, key=len, reverse=True):
            if s.startswith(candidate):
                initial = candidate
                break
        final = s[len(initial):]
        if initial in {"j", "q", "x"} and final.startswith("u"):
            final = "v" + final[1:]
        if initial in {"zh", "ch", "sh", "r", "z", "c", "s"} and final == "i":
            final = ""
        if final not in _FINALS:
            result.append(syllable)
            continue
        converted = _INITIALS.get(initial, "") + _FINALS[final]
        result.append(("˙" + converted) if tone == "˙" else converted + tone)
    return " ".join(result)


def chinese_readings(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin

        readings = lazy_pinyin(text, style=Style.TONE, errors=lambda chars: list(chars))
        if len(readings) == len(text):
            return list(readings)
        result = []
        for c in text:
            values = lazy_pinyin(c, style=Style.TONE, errors=lambda chars: list(chars))
            result.append(values[0] if values else c)
        return result
    except ImportError:
        return list(text)


INLINE = re.compile(
    rf"\[([{HAN}]+)\]\s*[(（]([{KANA}ー|｜]+)[)）]"
    rf"|([{HAN}]+)\s*[(（]([{KANA}ー|｜]+)[)）]"
)


def inline_readings(text: str) -> list[tuple[int, int, str]]:
    """Find inline ruby while retaining the original lyric text."""
    result = []
    for match in INLINE.finditer(text):
        base = match.group(1) or match.group(3)
        reading = (match.group(2) or match.group(4)).replace("|", "").replace("｜", "")
        start = match.start(1) if match.group(1) else match.start(3)
        result.append((start, match.end(), hiragana(reading)))
    return result


def strip_inline(text: str) -> str:
    def replace(match: re.Match) -> str:
        return match.group(1) or match.group(3) or ""

    return INLINE.sub(replace, text)


def _segments(text: str, language: str, annotation: str, reading_dict: dict, scope: str) -> list[tuple[str, str]]:
    overrides: list[tuple[int, int, str, str]] = []
    for start, end, reading in inline_readings(text):
        if language == "ja" or annotation in {"hiragana", "romaji"}:
            overrides.append((start, end, reading, "inline"))

    keys = sorted((str(k) for k in reading_dict if str(k)), key=len, reverse=True)
    if keys:
        pattern = re.compile("|".join(re.escape(k) for k in keys))
        for match in pattern.finditer(text):
            if any(match.start() < end and match.end() > start for start, end, _, _ in overrides):
                continue
            overrides.append((match.start(), match.end(), str(reading_dict[match.group()]), "dictionary"))
    overrides.sort()

    chinese = chinese_readings(text) if annotation in {"pinyin", "zhuyin"} else []
    result: list[tuple[str, str]] = []

    def convert(reading: str, surface: str, kind: str, following: str = "") -> str:
        if kind == "ja":
            if annotation == "romaji":
                return romaji(reading, following)
            return hiragana(reading)
        if annotation == "zhuyin":
            if re.search(r"[\u3100-\u312f]", reading):
                return reading
            return pinyin_to_zhuyin(reading)
        return reading

    def normal(start: int, end: int, after: str = "") -> None:
        part = text[start:end]
        if not part:
            return
        if annotation == "none":
            result.extend((token, "") for token in basic_tokens(part))
        elif annotation in {"hiragana", "romaji"}:
            pieces = _japanese_segments(part, reading_dict)
            if annotation == "romaji":
                pieces = [(s, (_guess_kanji_reading(s) or r) if r == s else r) for s, r in pieces]
            for index, (surface, reading) in enumerate(pieces):
                following = (pieces[index + 1][1] or pieces[index + 1][0]) if index + 1 < len(pieces) else after
                if has_han(surface):
                    output = convert(reading, surface, "ja", following)
                elif annotation == "romaji" and has_kana(surface):
                    output = romaji(reading or surface, following)
                elif scope == "all" and has_kana(surface):
                    output = hiragana(reading or surface)
                else:
                    output = ""
                if not any(c.isalnum() for c in surface):
                    output = ""
                result.append((surface, output))
        elif annotation in {"pinyin", "zhuyin"}:
            for i in range(start, end):
                c = text[i]
                reading = chinese[i] if i < len(chinese) else ""
                if has_han(c) and reading and reading != c:
                    result.append((c, pinyin_to_zhuyin(reading) if annotation == "zhuyin" else reading))
                else:
                    result.append((c, ""))
        else:
            result.extend((token, "") for token in basic_tokens(part))

    cursor = 0
    for start, end, reading, kind in overrides:
        normal(cursor, start, reading)
        surface = text[start:end]
        if annotation == "none":
            output = ""
        elif annotation == "hiragana" and kind == "dictionary":
            # Keep the user's chosen script, e.g. katakana furigana 聖戦=バトル.
            output = reading
        elif annotation in {"hiragana", "romaji"}:
            following = ""
            if annotation == "romaji" and hiragana(reading).endswith("っ") and text[end:end + 2].strip():
                following = japanese_reading(text[end:end + 8])
            output = convert(reading, surface, "ja", following)
        else:
            output = convert(reading, surface, "zh")
        result.append((surface, output))
        cursor = end
    normal(cursor, len(text))

    merged: list[tuple[str, str]] = []
    pending = ""
    for surface, reading in result:
        if not surface:
            continue
        if not any(c.isalnum() for c in surface):
            if merged:
                merged[-1] = (merged[-1][0] + surface, merged[-1][1])
            else:
                pending += surface
        else:
            merged.append((pending + surface, reading))
            pending = ""
    if pending:
        if merged:
            merged[-1] = (merged[-1][0] + pending, merged[-1][1])
        else:
            merged.append((pending, ""))
    return merged


def resolve_annotation(language: str, annotation: str) -> str:
    if annotation == "auto":
        return {"ja": "hiragana", "zh": "pinyin"}.get(language, "none")
    return annotation


def character_times(line: dict) -> list[tuple[float, float, float]]:
    text = str(line.get("text") or "")
    start = number(line.get("start"))
    end = max(start, number(line.get("end"), start))
    confidence = number(line.get("confidence"), 0.5)
    fallback = []
    count = max(1, len(text))
    for i in range(len(text)):
        fallback.append((start + (end - start) * i / count, start + (end - start) * (i + 1) / count, confidence))
    words = line.get("words") or []
    if not isinstance(words, list) or not words:
        return fallback
    result = list(fallback)
    cursor = 0
    for word in words:
        if not isinstance(word, dict):
            continue
        value = str(word.get("text") or "")
        if not value:
            continue
        index = text.find(value, cursor)
        if index < 0:
            value = value.strip()
            index = text.find(value, cursor) if value else -1
        if index < 0:
            continue
        ws = max(start, min(end, number(word.get("start"), start)))
        we = max(ws, min(end, number(word.get("end"), ws)))
        wc = number(word.get("confidence"), confidence)
        for j in range(len(value)):
            result[index + j] = (
                ws + (we - ws) * j / len(value),
                ws + (we - ws) * (j + 1) / len(value),
                wc,
            )
        cursor = index + len(value)
    return result


def annotate(
    lines: list,
    language: str = "auto",
    annotation: str = "auto",
    reading_dict: dict | None = None,
    scope: str = "kanji",
) -> list:
    language = normalize_language(language)
    annotation = annotation or "auto"
    if annotation not in {"none", "hiragana", "romaji", "pinyin", "zhuyin", "auto"}:
        raise ValueError("不支援的標音方式")
    reading_dict = reading_dict or {}
    if not isinstance(reading_dict, dict):
        raise ValueError("讀音字典格式不正確")
    normalized = [deepcopy(line) if isinstance(line, dict) else {"text": str(line)} for line in lines]
    if language == "auto":
        language = detect_language("\n".join(str(line.get("text") or "") for line in normalized))
    output = []
    for line in normalized:
        text = str(line.get("text") or "")
        line_language = language
        if language == "auto":
            line_language = detect_language(text)
        mode = resolve_annotation(line_language, annotation)
        segments = _segments(text, line_language, mode, reading_dict, scope)
        times = character_times(line)
        old_words = line.get("words") or []
        manual = {
            str(w.get("text")): str(w.get("reading") or "")
            for w in old_words
            if isinstance(w, dict) and (w.get("reading_locked") or w.get("manual_reading"))
        }
        words = []
        cursor = 0
        for surface, reading in segments:
            end = cursor + len(surface)
            span = times[cursor:end]
            start_time = span[0][0] if span else number(line.get("start"))
            end_time = span[-1][1] if span else start_time
            confidence = sum(t[2] for t in span) / len(span) if span else number(line.get("confidence"), 0.5)
            word = {
                "text": surface,
                "reading": reading,
                "start": round(start_time, 3),
                "end": round(max(start_time, end_time), 3),
                "confidence": round(confidence, 3),
            }
            if surface in manual and mode != "none":
                word["reading"] = manual[surface]
                word["reading_locked"] = True
            if mode != "none" and has_han(surface) and not word["reading"]:
                word["reading_uncertain"] = True
            words.append(word)
            cursor = end
        line["words"] = words
        output.append(line)
    return output


def phonetic_text(text: str, language: str) -> str:
    text = strip_inline(text)
    if language == "ja":
        return hiragana(japanese_reading(text))
    if language == "zh":
        return "".join(chinese_readings(text))
    return text
