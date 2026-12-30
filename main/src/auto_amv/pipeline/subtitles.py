"""Project subtitle settings, display timing, and ASS generation."""

from __future__ import annotations

import math
import re
import struct
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

FONTS = (
    "Noto Sans CJK TC",
    "Noto Sans CJK JP",
    "Noto Sans CJK SC",
    "Noto Serif CJK TC",
    "Noto Serif CJK JP",
)

DEFAULTS: dict[str, Any] = {
    "size": 72,
    "margin": 72,
    "layout": "single",
    "early": False,
    "font": "Noto Sans CJK TC",
    "color": "#ffffff",
    "highlight_color": "#ff5c8a",
    "outline_color": "#000000",
    "outline": 3,
    "shadow": 1,
    "bold": False,
    "karaoke": False,
    "annotation": "none",
    "language": "auto",
    "x": None,
    "y": None,
    "align": "center",
    "rows": [
        {"x": None, "y": None, "align": None},
        {"x": None, "y": None, "align": None},
    ],
    "auto_generate": False,
    "title": "",
    "artist": "",
    "reading_dict": {},
}

CHOICES = {
    "layout": {"single", "double", "bilingual"},
    "align": {"left", "center", "right"},
    "font": set(FONTS),
    "annotation": {"none", "hiragana", "romaji", "pinyin", "zhuyin"},
    "language": {"auto", "ja", "zh", "en", "ko"},
}
RANGES = {
    "size": (24, 200),
    "margin": (0, 400),
    "outline": (0, 12),
    "shadow": (0, 12),
}
BOOLS = {"early", "bold", "karaoke", "auto_generate"}


def validate_settings(incoming: Any, strict: bool = True) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise ValueError("字幕設定格式無效")
    unknown = set(incoming) - set(DEFAULTS)
    if unknown and strict:
        raise ValueError("包含不支援的字幕設定")
    result: dict[str, Any] = {}
    for key, value in incoming.items():
        if key not in DEFAULTS:
            continue
        if key in RANGES:
            low, high = RANGES[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"字幕設定 {key} 必須是數字")
            if not low <= value <= high:
                raise ValueError(f"字幕設定 {key} 超出允許範圍")
            result[key] = int(round(value))
        elif key in BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"字幕設定 {key} 必須是開關值")
            result[key] = value
        elif key in CHOICES:
            if not isinstance(value, str) or value not in CHOICES[key]:
                raise ValueError(f"不支援的字幕設定 {key}")
            result[key] = value
        elif key in {"color", "highlight_color", "outline_color"}:
            if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                raise ValueError("字幕顏色格式無效")
            result[key] = value.lower()
        elif key in {"x", "y"}:
            if value is None:
                result[key] = None
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("字幕位置無效")
                result[key] = round(float(value), 4)
        elif key == "rows":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError("雙排字幕位置格式無效")
            rows = []
            for row in value:
                if not isinstance(row, dict) or set(row) - {"x", "y", "align"}:
                    raise ValueError("雙排字幕位置格式無效")
                cleaned_row: dict[str, Any] = {"x": None, "y": None, "align": None}
                for axis in ("x", "y"):
                    coordinate = row.get(axis)
                    if coordinate is not None:
                        if (
                            isinstance(coordinate, bool)
                            or not isinstance(coordinate, (int, float))
                            or not math.isfinite(coordinate)
                            or not 0 <= coordinate <= 1
                        ):
                            raise ValueError("字幕位置無效")
                        cleaned_row[axis] = round(float(coordinate), 4)
                alignment = row.get("align")
                if alignment is not None:
                    if not isinstance(alignment, str) or alignment not in CHOICES["align"]:
                        raise ValueError("字幕對齊方式無效")
                    cleaned_row["align"] = alignment
                rows.append(cleaned_row)
            result[key] = rows
        elif key in {"title", "artist"}:
            if not isinstance(value, str) or len(value) > 200:
                raise ValueError("歌曲名稱或歌手格式無效")
            result[key] = value.strip()
        elif key == "reading_dict":
            if not isinstance(value, dict) or len(value) > 200:
                raise ValueError("讀音字典格式無效")
            cleaned = {}
            for word, reading in value.items():
                if (
                    not isinstance(word, str)
                    or not isinstance(reading, str)
                    or not word.strip()
                    or len(word) > 40
                    or len(reading) > 80
                ):
                    raise ValueError("讀音字典格式無效")
                cleaned[word.strip()] = reading.strip()
            result[key] = cleaned
    return result


def legacy_settings(render: dict[str, Any], result: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Convert absolute pixel settings from older projects to a 1080-based size."""
    result = result or {}
    width = float(render.get("width") or 1280)
    height = float(render.get("height") or 720)
    scale = 1080.0 / max(1.0, min(width, height))
    size = result.get("subtitle_size", render.get("subtitle_size", 56))
    margin = result.get("subtitle_margin", render.get("subtitle_margin", 48))
    settings = deepcopy(DEFAULTS)
    settings["size"] = max(24, min(200, int(round(float(size or 56) * scale))))
    settings["margin"] = max(0, min(400, int(round(float(margin if margin is not None else 48) * scale))))
    settings["outline"] = max(0, min(12, int(round(2 * scale))))
    settings["shadow"] = 0
    return settings


def effective_settings(config: dict[str, Any]) -> Optional[dict[str, Any]]:
    value = config.get("subtitles")
    if not isinstance(value, dict):
        return None
    return {**deepcopy(DEFAULTS), **value}


def output_mode(render: dict[str, Any]) -> str:
    mode = render.get("subtitle_output")
    if mode in {"burn", "embed", "none"}:
        return str(mode)
    return "burn" if render.get("burn_subtitles") else "none"


def display_events(lines: list[dict[str, Any]], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive display times without changing the sung timestamps."""
    layout = settings.get("layout", "single")
    early = bool(settings.get("early"))
    lead = 3.0 if early else 0.0
    tail = 0.3 if early and layout == "double" else 0.0
    order = sorted(range(len(lines)), key=lambda i: (float(lines[i].get("start") or 0), i))
    events: list[dict[str, Any]] = []
    row = 0
    previous: Optional[dict[str, Any]] = None
    for index in order:
        line = lines[index]
        start = max(0.0, float(line.get("start") or 0.0))
        end = max(start, float(line.get("end") or start))
        if layout == "double":
            if previous is None or start - float(previous.get("end") or 0) > 5.0:
                row = 0
            else:
                row = 1 - row
        events.append(
            {
                "index": index,
                "start": max(0.0, start - lead),
                "end": end + tail,
                "row": row if layout == "double" else 0,
            }
        )
        previous = line

    if layout != "double":
        # Several lines near the beginning can all be clamped to zero.
        i = 0
        while i < len(events):
            j = i + 1
            while j < len(events) and events[j]["start"] <= events[i]["start"] + 0.001:
                j += 1
            if j - i > 1 and early:
                begin = events[i]["start"]
                if j < len(events):
                    limit = events[j]["start"]
                else:
                    limit = float(lines[events[j - 1]["index"]].get("start") or 0.0)
                    if limit <= begin:
                        limit = events[j - 1]["end"]
                step = max(0.0, limit - begin) / (j - i)
                for offset in range(j - i):
                    events[i + offset]["start"] = begin + step * offset
            i = j
        for i in range(len(events) - 1):
            events[i]["end"] = min(events[i]["end"], events[i + 1]["start"]) if early else events[i]["end"]
            if not early and events[i]["end"] > events[i + 1]["start"]:
                events[i]["end"] = events[i + 1]["start"]
    else:
        last: dict[int, int] = {}
        for i, event in enumerate(events):
            prev = last.get(event["row"])
            if prev is not None:
                events[prev]["end"] = min(events[prev]["end"], event["start"])
            last[event["row"]] = i

    result = []
    for event in events:
        event["start"] = round(event["start"], 3)
        event["end"] = round(event["end"], 3)
        length = event["end"] - event["start"]
        if length <= 0:
            continue
        fade = min(0.15, length / 4) if early or layout != "double" else 0.0
        event["fade"] = round(fade, 3)
        result.append(event)
    return result


def char_width(char: str) -> float:
    if char == "\n":
        return 0.0
    code = ord(char)
    if code < 128:
        return 0.55
    return 1.0


def text_width(text: str) -> float:
    return sum(char_width(c) for c in text)


def wrap_text(text: str, max_units: float) -> list[str]:
    max_units = max(1.0, max_units)
    output: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        width = 0.0
        for char in paragraph:
            w = char_width(char)
            if current and width + w > max_units + 0.001:
                # Prefer breaking at a space for Latin text.
                space = current.rfind(" ")
                if space > 0 and ord(char) < 128:
                    output.append(current[:space])
                    current = current[space + 1 :]
                    width = text_width(current)
                else:
                    output.append(current)
                    current = ""
                    width = 0.0
            current += char
            width += w
        output.append(current)
    return output or [""]


def _ass_color(value: str) -> str:
    value = value.lstrip("#")
    r, g, b = value[0:2], value[2:4], value[4:6]
    return f"&H00{b}{g}{r}".upper()


def _inline_color(value: str) -> str:
    value = value.lstrip("#")
    return f"&H{value[4:6]}{value[2:4]}{value[0:2]}&".upper()


def line_words(line: dict[str, Any]) -> list[dict[str, Any]]:
    words = line.get("words")
    if not isinstance(words, list) or not words:
        return []
    if not all(isinstance(w, dict) for w in words):
        return []
    return words


def reading_text(line: dict[str, Any]) -> str:
    words = line_words(line)
    parts = []
    for word in words:
        reading = str(word.get("reading") or "").strip()
        if reading:
            parts.append(reading)
    return " ".join(parts)


_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆"
_KANA = r"\u3040-\u309f\u30a0-\u30ff"


def _hira(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "\u30a1" <= c <= "\u30f6" else c for c in text)


@lru_cache(maxsize=4096)
def split_ruby(text: str, reading: str, annotation: str) -> tuple[tuple[int, int, str], ...]:
    """Place a saved reading over its kanji, excluding surrounding kana and punctuation."""
    start, end = 0, len(text)
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    if start == end:
        return ((0, len(text), reading),)
    fallback = ((start, end, reading),)
    core = text[start:end]
    if annotation != "hiragana" or not re.search(f"[{_HAN}]", core):
        return fallback
    if re.fullmatch(f"[{_HAN}]+", core):
        return fallback
    if not re.fullmatch(f"[{_HAN}{_KANA}]+", core):
        return fallback

    runs = [(m.start() + start, m.end() + start, m.group(), bool(re.fullmatch(f"[{_HAN}]+", m.group())))
            for m in re.finditer(f"[{_HAN}]+|[^{_HAN}]+", core)]
    normalized = _hira(reading)
    if len(runs) > 20 or len(reading) > 200:
        return fallback

    # Dynamic programming avoids repeated searches on long or ambiguous words.
    memo: dict[tuple[int, int], Optional[tuple[tuple[int, int, str], ...]]] = {}

    def match(index: int, pos: int):
        key = (index, pos)
        if key in memo:
            return memo[key]
        answer = None
        if index == len(runs):
            if pos == len(reading):
                answer = ()
        else:
            a, b, value, han = runs[index]
            if not han:
                literal = _hira(value)
                if normalized.startswith(literal, pos):
                    answer = match(index + 1, pos + len(literal))
            else:
                # Prefer a reading length close to the number of kanji.
                candidates = range(pos + 1, len(reading) + 1)
                expected = pos + (b - a) * 2
                for stop in sorted(candidates, key=lambda n: (abs(n - expected), n)):
                    rest = match(index + 1, stop)
                    if rest is not None:
                        answer = ((a, b, reading[pos:stop]),) + rest
                        break
        memo[key] = answer
        return answer

    found = match(0, 0)
    return found if found else fallback


def ruby_parts(line: dict[str, Any], wrapped: list[str], annotation: str) -> list[dict[str, Any]]:
    if annotation == "none":
        return []
    words = line_words(line)
    text = str(line.get("text") or "")
    if not words or "".join(str(w.get("text") or "") for w in words) != text:
        return []

    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for word in words:
        value = str(word.get("text") or "")
        reading = str(word.get("reading") or "").strip()
        if reading and value:
            for a, b, part in split_ruby(value, reading, annotation):
                spans.append((cursor + a, cursor + b, part))
        cursor += len(value)

    # Map wrapped characters back to the original text; wrapping may remove spaces.
    locations: dict[int, tuple[int, int]] = {}
    cursor = 0
    for row_index, row in enumerate(wrapped):
        for column, char in enumerate(row):
            while cursor < len(text) and text[cursor] != char:
                cursor += 1
            if cursor >= len(text):
                return []
            locations[cursor] = (row_index, column)
            cursor += 1

    result: list[dict[str, Any]] = []
    for a, b, reading in spans:
        groups: dict[int, list[int]] = {}
        for index in range(a, b):
            if index in locations:
                row_index, column = locations[index]
                groups.setdefault(row_index, []).append(column)
        if not groups:
            continue
        total = sum(len(columns) for columns in groups.values())
        consumed = 0
        reading_start = 0
        for group_index, (row_index, columns) in enumerate(groups.items()):
            consumed += len(columns)
            reading_end = len(reading) if group_index == len(groups) - 1 else round(len(reading) * consumed / total)
            part = reading[reading_start:reading_end]
            reading_start = reading_end
            if part:
                result.append({"row": row_index, "start": columns[0], "end": columns[-1] + 1, "text": part})
    return result


@lru_cache(maxsize=16)
def _font_info(name: str, bold: bool):
    """Load the output font and determine how libass scales it."""
    family = "Serif" if "Serif" in name else "Sans"
    weight = "Bold" if bold else "Regular"
    from auto_amv.core.portable import fonts_dir

    path = fonts_dir() / f"Noto{family}CJK-{weight}.ttc"
    index = {"JP": 0, "KR": 1, "SC": 2, "TC": 3, "HK": 4}.get(name[-2:], 0)
    try:
        from PIL import ImageFont

        font = ImageFont.truetype(str(path), 100, index=index)
        ratio = 1.0
        with path.open("rb") as handle:
            header = handle.read(12)
            offset = 0
            if header[:4] == b"ttcf":
                handle.seek(12 + 4 * index)
                offset = struct.unpack(">I", handle.read(4))[0]
            handle.seek(offset + 4)
            count = struct.unpack(">H", handle.read(2))[0]
            handle.seek(offset + 12)
            tables = {}
            for _ in range(count):
                tag, _, table_offset, _ = struct.unpack(">4sIII", handle.read(16))
                tables[tag] = table_offset
            handle.seek(tables[b"head"] + 18)
            units = struct.unpack(">H", handle.read(2))[0]
            handle.seek(tables[b"OS/2"] + 74)
            ascent, descent = struct.unpack(">HH", handle.read(4))
            if units and ascent + descent:
                ratio = (ascent + descent) / units
        return font, ratio
    except Exception:
        return None, 1.0


@lru_cache(maxsize=16384)
def _unit_width(text: str, name: str, bold: bool) -> float:
    font, _ = _font_info(name, bold)
    if font is None:
        return text_width(text)
    try:
        return float(font.getlength(text)) / 100.0
    except Exception:
        return text_width(text)


def measured_width(text: str, size: float, settings: dict[str, Any]) -> float:
    return _unit_width(text, str(settings.get("font") or FONTS[0]), bool(settings.get("bold"))) * size


def _row_settings(settings: dict[str, Any], row: int) -> dict[str, Any]:
    rows = settings.get("rows")
    if isinstance(rows, list) and 0 <= row < len(rows) and isinstance(rows[row], dict):
        return rows[row]
    return {}


def _aligned_center(anchor: float, align: str, content_width: float, width: float, padding: float = 0) -> float:
    if align == "left":
        center = anchor + content_width / 2
    elif align == "right":
        center = anchor - content_width / 2
    else:
        center = anchor
    half = min(width / 2, content_width / 2 + padding)
    return min(max(center, half), max(half, width - half))


def _anchor(center: float, align: str, content_width: float) -> float:
    if align == "left":
        return center - content_width / 2
    if align == "right":
        return center + content_width / 2
    return center


def layout_events(
    lines: list[dict[str, Any]],
    settings: dict[str, Any],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Return positioned display events; coordinates are normalized to the frame."""
    scale = min(width, height) / 1080.0
    base = float(settings.get("size", 72)) * scale
    margin = float(settings.get("margin", 72)) * scale
    layout = settings.get("layout", "single")
    annotation = settings.get("annotation", "none")
    events = display_events(lines, settings)

    def block_height(line: dict[str, Any]) -> float:
        size = base
        available = max(width * 0.5, width - 2 * min(margin, width * 0.08))
        wrapped = wrap_text(str(line.get("text") or ""), available / max(1.0, size))
        if len(wrapped) > 2:
            size = max(base * 0.55, base * 2 / len(wrapped))
        return size

    # Use a consistent row spacing so alternating lines do not jump vertically.
    row_gap = base * (2.15 if annotation != "none" else 1.65)
    result = []
    for event in events:
        line = lines[event["index"]]
        size = block_height(line)
        available = max(width * 0.5, width - 2 * min(margin, width * 0.08))
        wrapped = wrap_text(str(line.get("text") or ""), available / max(1.0, size))
        if len(wrapped) > 3:
            size = max(base * 0.4, size * 3 / len(wrapped))
            wrapped = wrap_text(str(line.get("text") or ""), available / max(1.0, size))

        lower = height - margin - base * 0.6
        x = width / 2
        y = lower
        if layout in {"double", "bilingual"}:
            y = lower - row_gap if event["row"] == 0 else lower
        gx, gy = settings.get("x"), settings.get("y")
        if gx is not None and gy is not None:
            x = float(gx) * width
            y = float(gy) * height
            if layout in {"double", "bilingual"}:
                y += -row_gap / 2 if event["row"] == 0 else row_gap / 2
        row_config = _row_settings(settings, event["row"])
        align = row_config.get("align") or settings.get("align") or "center"
        if row_config.get("y") is not None:
            y = float(row_config["y"]) * height
        individual = line.get("x") is not None and line.get("y") is not None
        if individual:
            x = float(line["x"]) * width
            y = float(line["y"]) * height

        ruby = reading_text(line) if annotation != "none" else ""
        ruby_size = size * 0.45
        line_height = size + ruby_size * 1.2 if ruby and len(wrapped) > 1 else size
        half_h = (line_height * (len(wrapped) - 1) + size) / 2
        top_extra = ruby_size * 1.2 if ruby else 0
        translation = str(line.get("translation") or "").strip() if layout == "bilingual" else ""
        trans_size = size * 0.75
        trans_lines = wrap_text(translation, available / max(1.0, trans_size)) if translation else []
        bottom_extra = trans_size * 1.2 * len(trans_lines) if translation else 0

        widest = max([measured_width(part, size, settings) for part in wrapped] + [0])
        padding = max(0.0, float(settings.get("outline", 0))) * scale
        side = max(width * 0.025, padding + 2)
        anchor = None
        if not individual:
            if row_config.get("x") is not None:
                anchor = float(row_config["x"]) * width
            elif align == "left":
                anchor = side
            elif align == "right":
                anchor = width - side
        if anchor is not None:
            x = _aligned_center(anchor, align, widest, width, padding)
        else:
            half_w = min(width / 2, widest / 2 + padding)
            x = min(max(x, half_w), max(half_w, width - half_w))
        y = min(max(y, half_h + top_extra), max(half_h + top_extra, height - half_h - bottom_extra))

        translation_x = x
        translation_y = y + half_h + bottom_extra / 2
        translation_align = align
        translation_anchor = None
        if layout == "bilingual" and translation:
            second = _row_settings(settings, 1)
            translation_align = second.get("align") or align
            trans_width = max([measured_width(part, trans_size, settings) for part in trans_lines] + [0])
            if second.get("x") is not None:
                translation_anchor = float(second["x"]) * width
            elif second.get("align") in {"left", "right"}:
                translation_anchor = side if second["align"] == "left" else width - side
            elif second.get("align") == "center":
                translation_anchor = width / 2
            if translation_anchor is not None:
                translation_x = _aligned_center(translation_anchor, translation_align, trans_width, width, padding)
            elif individual:
                translation_x = x
            elif align == "left":
                translation_anchor = x - widest / 2
                translation_x = _aligned_center(translation_anchor, "left", trans_width, width, padding)
            elif align == "right":
                translation_anchor = x + widest / 2
                translation_x = _aligned_center(translation_anchor, "right", trans_width, width, padding)
            if second.get("y") is not None:
                half_trans = bottom_extra / 2
                translation_y = min(
                    max(float(second["y"]) * height, half_trans),
                    max(half_trans, height - half_trans),
                )

        parts = ruby_parts(line, wrapped, annotation)
        item = dict(event)
        item.update(
            {
                "x": round(x / width, 5),
                "y": round(y / height, 5),
                "size": round(size, 2),
                "line_height": round(line_height, 2),
                "lines": wrapped,
                "align": align,
                "anchor_x": round(
                    (anchor if anchor is not None else _anchor(x, align, widest)) / width, 5
                ),
                "ruby": ruby,
                "ruby_parts": parts,
                "ruby_size": round(ruby_size, 2),
                "ruby_y": round((y - half_h - ruby_size * 0.65) / height, 5),
                "translation": trans_lines,
                "translation_size": round(trans_size, 2),
                "translation_x": round(translation_x / width, 5),
                "translation_align": translation_align,
                "translation_anchor_x": round(
                    (
                        translation_anchor
                        if translation_anchor is not None
                        else _anchor(
                            translation_x,
                            translation_align,
                            max([measured_width(part, trans_size, settings) for part in trans_lines] + [0]),
                        )
                    )
                    / width,
                    5,
                ),
                "translation_y": round(translation_y / height, 5),
            }
        )
        result.append(item)
    return result


def _karaoke(
    line: dict[str, Any],
    wrapped: list[str],
    event_start: float,
) -> Optional[str]:
    from auto_amv.pipeline.lyrics import _ass_text

    words = line_words(line)
    if not words:
        return None
    text = str(line.get("text") or "")
    if "".join(str(w.get("text") or "") for w in words) != text:
        return None

    # Assign a time to every original character, then walk the wrapped output.
    chars: list[tuple[str, float, float]] = []
    for word in words:
        value = str(word.get("text") or "")
        start = float(word.get("start") or 0)
        end = max(start, float(word.get("end") or start))
        for i, char in enumerate(value):
            a = start + (end - start) * i / max(1, len(value))
            b = start + (end - start) * (i + 1) / max(1, len(value))
            chars.append((char, a, b))

    cursor = 0
    clock = 0
    output = []
    for row_index, row in enumerate(wrapped):
        if row_index:
            output.append(r"\N")
        for char in row:
            while cursor < len(chars) and chars[cursor][0] != char:
                cursor += 1
            if cursor >= len(chars):
                return None
            _, a, b = chars[cursor]
            cursor += 1
            start_cs = max(clock, int(round((a - event_start) * 100)))
            end_cs = max(start_cs, int(round((b - event_start) * 100)))
            if start_cs > clock:
                output.append("{\\k%d}" % (start_cs - clock))
            output.append("{\\kf%d}%s" % (end_cs - start_cs, _ass_text(char)))
            clock = end_cs
    return "".join(output)


def _karaoke_row(
    line: dict[str, Any],
    wrapped: list[str],
    event_start: float,
    row_index: int,
) -> Optional[str]:
    combined = _karaoke(line, wrapped, event_start)
    if combined is None:
        return None
    # Splitting is safe when the source itself contains no backslashes.
    if "\\" not in str(line.get("text") or ""):
        pieces = combined.split(r"\N")
        if len(pieces) == len(wrapped):
            return pieces[row_index]
    return _ass_text(wrapped[row_index])


def write_styled_ass(
    lines: list[dict[str, Any]],
    output_path: Path,
    width: int,
    height: int,
    settings: dict[str, Any],
) -> Path:
    from auto_amv.pipeline.lyrics import _ass_text, _ass_time

    settings = {**deepcopy(DEFAULTS), **settings}
    scale = min(width, height) / 1080.0
    size = max(1, round(float(settings["size"]) * scale))
    outline = round(float(settings["outline"]) * scale, 2)
    shadow = round(float(settings["shadow"]) * scale, 2)
    karaoke = bool(settings.get("karaoke"))
    primary = settings["highlight_color"] if karaoke else settings["color"]
    secondary = settings["color"] if karaoke else settings["highlight_color"]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{settings['font']},{size},{_ass_color(primary)},{_ass_color(secondary)},{_ass_color(settings['outline_color'])},&H80000000,{-1 if settings['bold'] else 0},0,0,0,100,100,0,0,1,{outline},{shadow},5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    output = []

    # libass sizes text by the font's full cell height; browsers use the em size.
    _, ass_ratio = _font_info(str(settings["font"]), bool(settings["bold"]))

    def add(
        layer: int,
        event: dict[str, Any],
        x: float,
        y: float,
        font_size: float,
        text: str,
        extra: str = "",
        alignment: int = 5,
    ) -> None:
        fade = int(round(float(event.get("fade") or 0) * 1000))
        ass_size = round(font_size * ass_ratio, 2)
        tags = f"\\an{alignment}\\pos({round(x * width)},{round(y * height)})\\fs{ass_size:g}"
        if fade:
            tags += f"\\fad({fade},{fade})"
        output.append(
            f"Dialogue: {layer},{_ass_time(event['start'])},{_ass_time(event['end'])},Default,,0,0,0,,{{{tags}{extra}}}{text}"
        )

    for event in layout_events(lines, settings, width, height):
        line = lines[event["index"]]
        text = r"\N".join(_ass_text(part) for part in event["lines"])
        extra = ""
        if karaoke:
            sung = _karaoke(line, event["lines"], event["start"])
            if sung is not None:
                text = sung
            else:
                extra = f"\\1c{_inline_color(settings['color'])}"
        align = event["align"]
        ass_align = {"left": 4, "center": 5, "right": 6}[align]
        main_widths = [measured_width(part, event["size"], settings) for part in event["lines"]]
        main_width = max(main_widths + [0])
        center = event["x"] * width
        main_anchor = _anchor(center, align, main_width)
        padding = outline
        center = _aligned_center(main_anchor, align, main_width, width, padding)

        if len(event["lines"]) == 1:
            add(1, event, center / width, event["y"], event["size"], text, extra)
        else:
            karaoke_rows = None
            if karaoke:
                karaoke_rows = [
                    _karaoke_row(line, event["lines"], event["start"], index)
                    for index in range(len(event["lines"]))
                ]
            for index, part in enumerate(event["lines"]):
                row_text = _ass_text(part)
                if karaoke_rows is not None and karaoke_rows[index] is not None:
                    row_text = karaoke_rows[index]
                row_y = event["y"] * height + (index - (len(event["lines"]) - 1) / 2) * event["line_height"]
                row_x = _anchor(center, align, main_width)
                add(1, event, row_x / width, row_y / height, event["size"], row_text, extra, ass_align)

        plain = f"\\1c{_inline_color(settings['color'])}"
        parts = event.get("ruby_parts") or []
        if parts:
            for part in parts:
                row_index = part["row"]
                row = event["lines"][row_index]
                row_width = main_widths[row_index]
                if align == "left":
                    left = center - main_width / 2
                elif align == "right":
                    left = center + main_width / 2 - row_width
                else:
                    left = center - row_width / 2
                a = measured_width(row[:part["start"]], event["size"], settings)
                b = measured_width(row[:part["end"]], event["size"], settings)
                ruby_center = left + (a + b) / 2
                ruby_size = event["ruby_size"]
                ruby_width = measured_width(part["text"], ruby_size, settings)

                # Keep long readings from overlapping the preceding or following annotation.
                base_width = max(1.0, b - a)
                same_row = [p for p in parts if p["row"] == row_index]
                position = same_row.index(part)
                left_limit = left
                right_limit = left + row_width
                if position > 0:
                    prev = same_row[position - 1]
                    prev_end = measured_width(row[:prev["end"]], event["size"], settings)
                    left_limit = left + (prev_end + a) / 2
                if position + 1 < len(same_row):
                    nxt = same_row[position + 1]
                    next_start = measured_width(row[:nxt["start"]], event["size"], settings)
                    right_limit = left + (b + next_start) / 2
                allowed = max(base_width, 2 * min(ruby_center - left_limit, right_limit - ruby_center))
                allowed = min(allowed, width * 0.94)
                if ruby_width > allowed > 0:
                    ruby_size = max(event["size"] * 0.25, ruby_size * allowed / ruby_width)
                    ruby_width = measured_width(part["text"], ruby_size, settings)
                half_ruby = min(width / 2, ruby_width / 2)
                ruby_center = min(max(ruby_center, half_ruby), max(half_ruby, width - half_ruby))
                row_y = event["y"] * height + (row_index - (len(event["lines"]) - 1) / 2) * event["line_height"]
                ruby_y = row_y - event["size"] / 2 - ruby_size * 0.55
                add(2, event, ruby_center / width, ruby_y / height, round(ruby_size, 2), _ass_text(part["text"]), plain)
        elif event["ruby"]:
            ruby_size = event["ruby_size"]
            ruby_width = measured_width(event["ruby"], ruby_size, settings)
            if ruby_width > width * 0.94:
                ruby_size = round(ruby_size * width * 0.94 / ruby_width, 2)
            add(1, event, center / width, event["ruby_y"], ruby_size, _ass_text(event["ruby"]), plain)

        if event["translation"]:
            trans_align = event["translation_align"]
            trans_width = max(
                [measured_width(part, event["translation_size"], settings) for part in event["translation"]] + [0]
            )
            second = _row_settings(settings, 1)
            if second.get("x") is None and second.get("align") is None and align in {"left", "right"}:
                trans_anchor = _anchor(center, align, main_width)
            else:
                trans_anchor = float(event["translation_anchor_x"]) * width
            trans_center = _aligned_center(trans_anchor, trans_align, trans_width, width, padding)
            for index, part in enumerate(event["translation"]):
                trans_y = (
                    event["translation_y"] * height
                    + (index - (len(event["translation"]) - 1) / 2) * event["translation_size"]
                )
                trans_x = _anchor(trans_center, trans_align, trans_width)
                add(
                    1,
                    event,
                    trans_x / width,
                    trans_y / height,
                    event["translation_size"],
                    _ass_text(part),
                    plain,
                    {"left": 4, "center": 5, "right": 6}[trans_align],
                )
    output_path.write_text(header + "\n".join(output) + "\n", encoding="utf-8")
    return output_path


def render_subtitles(
    lines: list[dict[str, Any]],
    output_path: Path,
    width: int,
    height: int,
    config: dict[str, Any],
) -> Path:
    from auto_amv.pipeline.lyrics import detect_subtitle_font, write_ass

    settings = effective_settings(config)
    if settings is not None:
        return write_styled_ass(lines, output_path, width, height, settings)
    render = config.get("render") or {}
    return write_ass(
        lines,
        output_path,
        width,
        height,
        detect_subtitle_font(),
        font_size=int(render.get("subtitle_size", 56)),
        margin=int(render.get("subtitle_margin", 48)),
    )
