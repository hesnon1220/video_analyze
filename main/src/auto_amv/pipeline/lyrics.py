from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

LRC_LINE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\](.*)")


def parse_lyrics(path: Path, duration: float) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        items = _parse_json(text)
    elif suffix == ".lrc":
        items = _parse_lrc(text)
    else:
        items = _parse_plain(text, duration)
    return _normalize(items, duration)


def write_ass(lines: list[dict[str, Any]], output_path: Path, width: int, height: int, font_name: str) -> Path:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},42,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,48,48,42,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for item in lines:
        events.append(
            "Dialogue: 0,{start},{end},Default,,0,0,0,,{text}".format(
                start=_ass_time(float(item["start"])),
                end=_ass_time(float(item["end"])),
                text=_ass_text(str(item["text"])),
            )
        )
    output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_path


def detect_subtitle_font() -> str:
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
        match = LRC_LINE.match(raw_line.strip())
        if not match:
            continue
        minutes, seconds, fraction, lyric = match.groups()
        frac = (fraction or "0").ljust(3, "0")[:3]
        start = int(minutes) * 60 + int(seconds) + int(frac) / 1000
        lyric = lyric.strip()
        if lyric:
            items.append({"start": start, "end": None, "text": lyric})
    items.sort(key=lambda item: item["start"])
    return items


def _parse_plain(text: str, duration: float) -> list[dict[str, Any]]:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows:
        return []
    slot = max(duration / len(rows), 1.5)
    items = []
    for index, row in enumerate(rows):
        start = min(index * slot, max(duration - 0.4, 0.0))
        items.append({"start": start, "end": min(start + slot, duration), "text": row})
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
