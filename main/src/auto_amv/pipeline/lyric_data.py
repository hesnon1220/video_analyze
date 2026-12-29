"""Preserve and validate per-line subtitle metadata."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

META = ("id", "words", "translation", "source", "confidence", "locked")


def metadata(item: dict[str, Any]) -> dict[str, Any]:
    return {key: deepcopy(item[key]) for key in META if key in item}


def _time(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("歌詞時間格式無效")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("歌詞時間格式無效") from None
    if not math.isfinite(number):
        raise ValueError("歌詞時間格式無效")
    return number


def clean_metadata(item: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if item.get("id") is not None:
        result["id"] = str(item["id"])[:64]
    if "translation" in item:
        translation = item.get("translation") or ""
        if not isinstance(translation, str) or len(translation) > 400:
            raise ValueError("歌詞翻譯格式無效")
        result["translation"] = translation
    if "source" in item:
        result["source"] = str(item.get("source") or "")[:40]
    if item.get("confidence") is not None:
        result["confidence"] = round(max(0.0, min(1.0, _time(item["confidence"]))), 3)
    if "locked" in item:
        result["locked"] = bool(item["locked"])
    if "words" in item:
        words = item.get("words") or []
        if not isinstance(words, list) or len(words) > 400:
            raise ValueError("逐字歌詞格式無效")
        cleaned = []
        for word in words:
            if not isinstance(word, dict):
                raise ValueError("逐字歌詞格式無效")
            text = str(word.get("text") or "")
            reading = str(word.get("reading") or "")
            if len(text) > 200 or len(reading) > 200:
                raise ValueError("逐字歌詞太長")
            start = _time(word.get("start") or 0)
            end = _time(word.get("end") or start)
            entry: dict[str, Any] = {
                "text": text,
                "reading": reading,
                "start": round(max(0.0, start), 3),
                "end": round(max(0.0, start, end), 3),
            }
            if word.get("confidence") is not None:
                entry["confidence"] = round(max(0.0, min(1.0, _time(word["confidence"]))), 3)
            cleaned.append(entry)
        result["words"] = cleaned
    return result


def retime_words(previous: dict[str, Any], start: float, end: float) -> list[dict[str, Any]]:
    words = deepcopy(previous.get("words") or [])
    old_start = float(previous.get("start") or 0)
    old_end = float(previous.get("end") or old_start)
    if not words:
        return []
    if abs(old_start - start) < 0.001 and abs(old_end - end) < 0.001:
        return words
    old_length = old_end - old_start
    ratio = (end - start) / old_length if old_length > 0 else 1.0
    for word in words:
        for key in ("start", "end"):
            value = float(word.get(key) or 0)
            word[key] = round(max(start, min(end, start + (value - old_start) * ratio)), 3)
    return words


def distribute_words(text: str, start: float, end: float) -> list[dict[str, Any]]:
    import re

    tokens = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?|\s+|.", text)
    weights = [0 if token.isspace() else 1 for token in tokens]
    total = sum(weights) or 1
    cursor = start
    result = []
    for token, weight in zip(tokens, weights):
        following = cursor + (end - start) * weight / total
        result.append({"text": token, "reading": "", "start": round(cursor, 3), "end": round(following, 3)})
        cursor = following
    return result


def validate_lines(incoming: Any, duration: float, sort: bool = True) -> list[dict[str, Any]]:
    from auto_amv.pipeline.lyrics import lyric_position

    if not isinstance(incoming, list) or len(incoming) > 2000:
        raise ValueError("歌詞格式無效")
    result = []
    for index, item in enumerate(incoming):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index + 1} 句歌詞格式無效")
        start = _time(item.get("start"))
        end = _time(item.get("end"))
        text = item.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 200:
            raise ValueError(f"第 {index + 1} 句歌詞需為 1 到 200 字")
        if start < 0 or end - start < 0.199:
            raise ValueError(f"第 {index + 1} 句歌詞時間無效，每句至少 0.2 秒")
        if duration and end > duration + 0.01:
            raise ValueError(f"第 {index + 1} 句歌詞超出歌曲長度")
        line: dict[str, Any] = {"start": round(start, 3), "end": round(end, 3), "text": text}
        line.update(clean_metadata(item))
        if item.get("x") is not None or item.get("y") is not None:
            position = lyric_position(item)
            if not position:
                raise ValueError(f"第 {index + 1} 句歌詞的畫面位置無效")
            line.update(position)
        result.append(line)
    if sort:
        result.sort(key=lambda line: line["start"])
    return result
