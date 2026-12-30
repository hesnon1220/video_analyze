from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

LRC_TAG = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")


def plain_lyric_alignment_mode(
    duration: float,
    alignment: Optional[dict[str, Any]] = None,
) -> str:
    return "vocal" if _alignment_windows(duration, alignment) else "even"


def parse_lyrics(
    path: Path,
    duration: float,
    alignment: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        items = _parse_json(text)
    elif suffix == ".lrc":
        items = _parse_lrc(text)
    else:
        items = _parse_plain(text, duration, alignment)
    return _normalize(items, duration)


def lyric_position(item: dict[str, Any]) -> dict[str, float]:
    """Return the normalized center of a repositioned lyric, if one was saved."""
    x, y = item.get("x"), item.get("y")
    if x is None or y is None:
        return {}
    try:
        fx, fy = float(x), float(y)
    except (TypeError, ValueError):
        return {}
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return {}
    return {"x": round(max(0.0, min(1.0, fx)), 4), "y": round(max(0.0, min(1.0, fy)), 4)}


def write_ass(
    lines: list[dict[str, Any]],
    output_path: Path,
    width: int,
    height: int,
    font_name: str,
    font_size: int = 56,
    margin: int = 48,
) -> Path:
    size = max(18, min(int(font_size), 96))
    edge = max(12, min(int(margin), 160))
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,{edge},{edge},{edge},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for item in lines:
        position = lyric_position(item)
        prefix = ""
        if position:
            x = round(position["x"] * width)
            y = round(position["y"] * height)
            prefix = "{\\an5\\pos(" + str(x) + "," + str(y) + ")}"
        events.append(
            "Dialogue: 0,{start},{end},Default,,0,0,0,,{text}".format(
                start=_ass_time(float(item["start"])),
                end=_ass_time(float(item["end"])),
                text=prefix + _ass_text(str(item["text"])),
            )
        )
    output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_path


def detect_subtitle_font() -> str:
    from auto_amv.core.portable import bundled_font

    if bundled_font() is not None:
        return "Noto Sans CJK TC"
    windows_fonts = [
        (Path(r"C:\Windows\Fonts\msjh.ttc"), "Microsoft JhengHei"),
        (Path(r"C:\Windows\Fonts\msyh.ttc"), "Microsoft YaHei"),
        (Path(r"C:\Windows\Fonts\msgothic.ttc"), "MS Gothic"),
    ]
    linux_fonts = [
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), "Noto Sans CJK TC"),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"), "Noto Sans CJK TC"),
        (Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"), "Noto Sans CJK TC"),
    ]
    for path, name in windows_fonts + linux_fonts:
        if path.exists():
            return name
    return "Arial"


def _parse_json(text: str) -> list[dict[str, Any]]:
    payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("lines") or payload.get("lyrics") or []
    if not isinstance(payload, list):
        raise ValueError("歌詞 JSON 格式不正確")
    items = []
    for raw in payload:
        if not isinstance(raw, dict):
            continue
        items.append(
            {
                "start": float(raw.get("start", 0.0)),
                "end": float(raw["end"]) if raw.get("end") is not None else None,
                "text": str(raw.get("text") or raw.get("lyric") or "").strip(),
            }
        )
    return items


def _parse_lrc(text: str) -> list[dict[str, Any]]:
    items = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("@"):
            continue
        tags = list(LRC_TAG.finditer(line))
        if not tags:
            continue
        lyric = LRC_TAG.sub("", line).strip()
        if not lyric or lyric.startswith("@"):
            continue
        start = _lrc_seconds(tags[0])
        end = _lrc_seconds(tags[-1]) if len(tags) > 1 else None
        if end is not None and end <= start:
            end = None
        items.append({"start": start, "end": end, "text": lyric})
    items.sort(key=lambda item: item["start"])
    return items


def _lrc_seconds(match: re.Match[str]) -> float:
    minutes, seconds, fraction = match.groups()
    frac = fraction or "0"
    if len(frac) == 1:
        value = int(frac) / 10
    elif len(frac) == 2:
        value = int(frac) / 100
    else:
        value = int(frac[:3]) / 1000
    return int(minutes) * 60 + int(seconds) + value


def _parse_plain(
    text: str,
    duration: float,
    alignment: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows:
        return []
    windows = _alignment_windows(duration, alignment)
    windows = _prefer_lyric_sections(windows, alignment)
    if windows:
        return _place_lines(rows, windows, duration)
    intro = min(max(duration * 0.08, 0.0), 4.0) if duration >= 12 else 0.0
    usable = max(duration - intro, 0.4)
    slot = max(usable / len(rows), 1.2)
    items = []
    for index, row in enumerate(rows):
        start = min(intro + index * slot, max(duration - 0.4, 0.0))
        items.append({"start": start, "end": min(start + slot, duration), "text": row})
    return items


def _alignment_windows(
    duration: float,
    alignment: Optional[dict[str, Any]],
) -> list[tuple[float, float]]:
    if not alignment or duration <= 0:
        return []
    curve = alignment.get("vocal_activity") or alignment.get("energy_curve") or []
    if len(curve) < 4:
        return []
    values = [float(item.get("value") or 0.0) for item in curve]
    times = [float(item.get("time") or 0.0) for item in curve]
    ranked = sorted(values)
    threshold = max(0.28, ranked[len(ranked) // 2])
    windows: list[tuple[float, float]] = []
    start = None
    for time, value in zip(times, values):
        active = value >= threshold
        if active and start is None:
            start = time
        elif not active and start is not None:
            if time - start >= 0.6:
                windows.append((start, time))
            start = None
    if start is not None and duration - start >= 0.6:
        windows.append((start, duration))
    merged: list[tuple[float, float]] = []
    for window in windows:
        if merged and window[0] - merged[-1][1] <= 0.45:
            merged[-1] = (merged[-1][0], window[1])
        else:
            merged.append(window)
    covered = sum(end - start for start, end in merged)
    if covered < duration * 0.18:
        return []
    return merged


def _prefer_lyric_sections(
    windows: list[tuple[float, float]],
    alignment: Optional[dict[str, Any]],
) -> list[tuple[float, float]]:
    sections = (alignment or {}).get("sections") or []
    if not windows or not sections:
        return windows
    lyric_labels = {"verse", "chorus", "bridge"}
    preferred = []
    for start, end in windows:
        for section in sections:
            if str(section.get("label") or "") not in lyric_labels:
                continue
            left = max(start, float(section.get("start") or 0.0))
            right = min(end, float(section.get("end") or 0.0))
            if right - left >= 0.6:
                preferred.append((left, right))
    return preferred or windows


def _place_lines(
    rows: list[str],
    windows: list[tuple[float, float]],
    duration: float,
) -> list[dict[str, Any]]:
    spans = []
    for start, end in windows:
        cursor = start
        while cursor < end:
            spans.append(cursor)
            cursor += 0.2
    if not spans:
        return []
    items = []
    total = len(rows)
    for index, row in enumerate(rows):
        start_idx = int(index * len(spans) / total)
        end_idx = int((index + 1) * len(spans) / total)
        start = spans[min(start_idx, len(spans) - 1)]
        end = spans[min(max(end_idx, start_idx + 1), len(spans) - 1)]
        if index == total - 1:
            end = min(duration, max(end, windows[-1][1]))
        items.append({"start": start, "end": max(end, start + 0.8), "text": row})
    return items


def _normalize(items: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    cleaned = [item for item in items if item.get("text")]
    cleaned.sort(key=lambda item: float(item["start"]))
    normalized = []
    for index, item in enumerate(cleaned):
        start = max(0.0, float(item["start"]))
        if start >= duration:
            continue
        if item.get("end") is None:
            next_start = float(cleaned[index + 1]["start"]) if index + 1 < len(cleaned) else duration
            end = next_start
        else:
            end = float(item["end"])
        end = min(max(end, start + 0.4), duration)
        normalized.append({"start": round(start, 3), "end": round(end, 3), "text": item["text"]})
    return normalized


def _ass_time(seconds: float) -> str:
    total = max(0.0, seconds)
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    secs = total % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def _ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")
