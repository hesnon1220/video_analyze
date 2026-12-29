from __future__ import annotations

import math
import re
import unicodedata
from copy import deepcopy
from difflib import SequenceMatcher

from auto_amv.pipeline.auto_lyrics_annotation import annotate, basic_tokens, strip_inline
from auto_amv.pipeline.auto_lyrics_web import number


def normalized_chars(text: str) -> list[tuple[str, int]]:
    result = []
    for index, char in enumerate(text):
        for c in unicodedata.normalize("NFKC", char).casefold():
            if unicodedata.category(c)[0] in {"L", "N"}:
                if "\u30a1" <= c <= "\u30f6":
                    c = chr(ord(c) - 0x60)
                result.append((c, index))
    return result


def norm(text: str) -> str:
    return "".join(c for c, _ in normalized_chars(str(text or "")))


def timed_chars(segments: list[dict]) -> list[dict]:
    result = []
    for segment in segments:
        words = segment.get("words") or []
        if not words:
            words = [segment]
        for word in words:
            chars = normalized_chars(str(word.get("text") or ""))
            start = number(word.get("start"))
            end = max(start, number(word.get("end"), start))
            confidence = number(word.get("confidence"), number(segment.get("confidence"), 0.5))
            for i, (char, _) in enumerate(chars):
                result.append({
                    "char": char,
                    "start": start + (end - start) * i / len(chars),
                    "end": start + (end - start) * (i + 1) / len(chars),
                    "confidence": confidence,
                })
    return result


def match_sequences(a: str, b: str) -> dict[int, int]:
    if not a or not b:
        return {}
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.a + offset] = block.b + offset
    return mapping


def similarity(reference: str, recognized: str) -> tuple[float, float, float]:
    a, b = norm(reference), norm(recognized)
    if not a or not b:
        return 0.0, 0.0, 0.0
    matched = len(match_sequences(a, b))
    ref_coverage = matched / len(a)
    asr_coverage = matched / len(b)
    # Favor coverage of the recognized audio so TV-size cuts can match full songs.
    score = 0.7 * asr_coverage + 0.3 * ref_coverage
    if ref_coverage < 0.15:
        score *= 0.6
    return score, ref_coverage, asr_coverage


def phonetic(text: str, language: str) -> str:
    if language == "ja":
        from auto_amv.pipeline.auto_lyrics_annotation import japanese_reading

        return norm("".join(japanese_reading(line) for line in text.splitlines()))
    if language == "zh":
        try:
            from pypinyin import lazy_pinyin

            return norm(" ".join(lazy_pinyin(text)))
        except ImportError:
            return norm(text)
    return norm(text)


def split_asr(segments: list[dict], language: str) -> list[dict]:
    result = []
    limit = 24 if language in {"ja", "zh"} else 70
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        words = segment.get("words") or []
        if not words or norm("".join(str(w.get("text") or "") for w in words)) != norm(text):
            if len(text) <= limit:
                result.append(deepcopy(segment))
                continue
            tokens = basic_tokens(text)
            start, end = number(segment.get("start")), number(segment.get("end"))
            words = []
            for i, token in enumerate(tokens):
                words.append({
                    "text": token,
                    "start": start + (end - start) * i / max(1, len(tokens)),
                    "end": start + (end - start) * (i + 1) / max(1, len(tokens)),
                    "confidence": number(segment.get("confidence"), 0.5),
                })
        current: list[dict] = []

        def flush() -> None:
            if not current:
                return
            value = "".join(str(w.get("text") or "") for w in current).strip()
            if value:
                result.append({
                    "text": value,
                    "start": number(current[0].get("start")),
                    "end": number(current[-1].get("end")),
                    "confidence": sum(number(w.get("confidence"), 0.5) for w in current) / len(current),
                    "words": deepcopy(current),
                })
            current.clear()

        for index, word in enumerate(words):
            current.append(word)
            value = "".join(str(w.get("text") or "") for w in current)
            next_word = words[index + 1] if index + 1 < len(words) else None
            pause = number(next_word.get("start")) - number(word.get("end")) if next_word else 0
            punctuation = bool(re.search(r"[。！？!?；;]\s*$", value))
            if len(value.strip()) >= limit or pause >= 0.8 or (punctuation and len(value.strip()) >= 4):
                flush()
        flush()
    return result


def _interpolate(values: list, lower: float, upper: float) -> list[tuple[float, float, float]]:
    """Fill unmatched character timings between known anchors."""
    n = len(values)
    result = list(values)
    i = 0
    while i < n:
        if result[i] is not None:
            i += 1
            continue
        j = i
        while j < n and result[j] is None:
            j += 1
        left = result[i - 1][1] if i > 0 else lower
        right = result[j][0] if j < n else upper
        if right < left:
            right = left
        # Avoid stretching a few unmatched characters across a long instrumental gap.
        natural = max(0.12, 0.22 * (j - i))
        if i == 0 and j < n:
            left = max(left, right - natural)
        elif j == n and i > 0:
            right = min(right, left + natural)
        for k in range(i, j):
            a = left + (right - left) * (k - i) / (j - i)
            b = left + (right - left) * (k - i + 1) / (j - i)
            result[k] = (a, b, 0.25)
        i = j
    return result


def _active_mapper(energy, duration: float):
    regions = energy.regions(gap=0.6) if energy is not None else []
    regions = [(max(0.0, a), min(duration, b)) for a, b in regions if a < duration]
    if not regions:
        regions = [(0.0, duration)]
    total = sum(b - a for a, b in regions)

    def convert(fraction: float) -> float:
        target = max(0.0, min(1.0, fraction)) * total
        for a, b in regions:
            if target <= b - a:
                return a + target
            target -= b - a
        return regions[-1][1]

    return convert


def align_reference(
    reference: list[dict],
    segments: list[dict],
    duration: float,
    *,
    source: str,
    energy=None,
    trim_unmatched: bool = False,
    check=None,
) -> list[dict]:
    if not reference:
        return []
    refs = deepcopy(reference)
    ref_chars: list[str] = []
    positions: list[tuple[int, int]] = []
    for li, line in enumerate(refs):
        text = str(line.get("text") or "")
        for char, index in normalized_chars(text):
            ref_chars.append(char)
            positions.append((li, index))
    recognized = timed_chars(segments)
    asr = "".join(c["char"] for c in recognized)
    mapping = match_sequences("".join(ref_chars), asr)

    # Remove isolated accidental matches, which are common with repeated characters.
    if mapping and len(ref_chars) > 8:
        filtered = {}
        for i, j in mapping.items():
            adjacent = mapping.get(i - 1) == j - 1 or mapping.get(i + 1) == j + 1
            if adjacent:
                filtered[i] = j
        if filtered:
            mapping = filtered

    line_indices: list[list[int]] = [[] for _ in refs]
    for i, (li, _) in enumerate(positions):
        line_indices[li].append(i)

    if trim_unmatched and mapping:
        matched_lines = [
            li for li, indices in enumerate(line_indices)
            if indices and sum(i in mapping for i in indices) / len(indices) >= 0.35
        ]
        if matched_lines:
            first, last = matched_lines[0], matched_lines[-1]
            # Keep a single neighboring line if it has at least some matching content.
            if first > 0 and any(i in mapping for i in line_indices[first - 1]):
                first -= 1
            if last + 1 < len(refs) and any(i in mapping for i in line_indices[last + 1]):
                last += 1
            if first > 0 or last < len(refs) - 1:
                return align_reference(
                    refs[first:last + 1], segments, duration,
                    source=source, energy=energy, trim_unmatched=False, check=check,
                )

    timings: list = [None] * len(ref_chars)
    for i, j in mapping.items():
        item = recognized[j]
        timings[i] = (item["start"], item["end"], item["confidence"])

    # Use supplied timestamps as anchors for lines that recognition missed.
    offsets = []
    for li, line in enumerate(refs):
        if line.get("start") is None:
            continue
        indices = line_indices[li]
        matched = [i for i in indices if i in mapping]
        if matched:
            i = matched[0]
            offsets.append(recognized[mapping[i]]["start"] - number(line.get("start")))
    offset = sorted(offsets)[len(offsets) // 2] if offsets else 0.0

    active = _active_mapper(energy, duration)
    total = max(1, len(ref_chars))
    for li, line in enumerate(refs):
        if check:
            check()
        indices = line_indices[li]
        if not indices:
            continue
        matched_count = sum(i in mapping for i in indices)
        if matched_count:
            continue
        if line.get("start") is not None:
            start = max(0.0, min(duration, number(line["start"]) + offset))
            raw_end = line.get("end")
            end = number(raw_end, start + max(1.0, len(indices) * 0.25)) + offset if raw_end is not None else start + max(1.0, len(indices) * 0.25)
            end = min(duration, max(start, end), start + max(2.0, len(indices) * 0.65))
            previous = next((timings[k][1] for k in range(indices[0] - 1, -1, -1) if timings[k] is not None), 0.0)
            following = next((timings[k][0] for k in range(indices[-1] + 1, len(timings)) if timings[k] is not None), duration)
            if start >= previous - 0.05 and end <= following + 0.05 and end > start:
                for k, i in enumerate(indices):
                    timings[i] = (
                        start + (end - start) * k / len(indices),
                        start + (end - start) * (k + 1) / len(indices),
                        0.35,
                    )
        elif not mapping:
            for k, i in enumerate(indices):
                timings[i] = (active(i / total), active((i + 1) / total), 0.2)

    if ref_chars:
        timings = _interpolate(timings, 0.0, duration)

    output = []
    for li, line in enumerate(refs):
        text = str(line.get("text") or "")
        indices = line_indices[li]
        if indices:
            start = max(0.0, min(duration, timings[indices[0]][0]))
            end = max(start, min(duration, timings[indices[-1]][1]))
        else:
            start = max(0.0, min(duration, number(line.get("start"), output[-1]["end"] if output else 0)))
            end = min(duration, max(start, number(line.get("end"), start + 0.5)))
        char_map = {}
        for i in indices:
            char_map[positions[i][1]] = timings[i]
        words = []
        cursor = 0
        previous_time = start
        for token in basic_tokens(text):
            found = [char_map[k] for k in range(cursor, cursor + len(token)) if k in char_map]
            if found:
                ws, we = found[0][0], found[-1][1]
                confidence = sum(x[2] for x in found) / len(found)
            else:
                ws = we = previous_time
                confidence = 0.2
            ws = max(start, min(end, ws))
            we = max(ws, min(end, we))
            words.append({"text": token, "reading": "", "start": round(ws, 3), "end": round(we, 3), "confidence": round(confidence, 3)})
            previous_time = we
            cursor += len(token)
        coverage = sum(i in mapping for i in indices) / len(indices) if indices else 0.0
        confidence = (sum(w["confidence"] for w in words) / len(words)) if words else 0.0
        if source != "asr":
            confidence = confidence * (0.5 + 0.5 * coverage)
        item = {
            "id": str(line.get("id") or f"lyr_{li + 1:03d}"),
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
            "translation": str(line.get("translation") or ""),
            "words": words,
            "source": source,
            "confidence": round(max(0.0, min(1.0, confidence)), 3),
            "locked": bool(line.get("locked", False)),
        }
        for key in ("x", "y", "manual", "edited"):
            if key in line:
                item[key] = deepcopy(line[key])
        output.append(item)
    return finalize(output, duration, energy)


def rescale_words(line: dict, start: float, end: float) -> None:
    old_start, old_end = number(line.get("start")), number(line.get("end"))
    words = line.get("words") or []
    for word in words:
        if old_end > old_start:
            a = (number(word.get("start"), old_start) - old_start) / (old_end - old_start)
            b = (number(word.get("end"), old_end) - old_start) / (old_end - old_start)
        else:
            a, b = 0.0, 1.0
        word["start"] = round(start + max(0.0, min(1.0, a)) * (end - start), 3)
        word["end"] = round(max(word["start"], start + max(0.0, min(1.0, b)) * (end - start)), 3)
    line["start"] = round(start, 3)
    line["end"] = round(end, 3)


def finalize(lines: list[dict], duration: float, energy=None) -> list[dict]:
    result = deepcopy(lines)
    for i, line in enumerate(result):
        if line.get("locked") and line.get("_preserve"):
            line.pop("_preserve", None)
            continue
        start = max(0.0, min(duration, number(line.get("start"))))
        end = max(start, min(duration, number(line.get("end"), start)))
        if i > 0:
            previous = result[i - 1]
            if start < previous["end"]:
                if start > previous["start"]:
                    if not previous.get("locked"):
                        rescale_words(previous, previous["start"], start)
                    else:
                        start = previous["end"]
                else:
                    start = previous["end"]
            end = max(end, start)
        upper = duration
        if i + 1 < len(result):
            next_start = number(result[i + 1].get("start"), duration)
            if next_start > start:
                upper = min(duration, next_start)
        lower = result[i - 1]["end"] if i > 0 else 0.0
        if energy is not None and end > start:
            start, end = energy.refine(start, end, lower, max(lower, upper))
        if end <= start:
            end = min(duration, start + 0.2)
            if i + 1 < len(result):
                following = number(result[i + 1].get("start"), duration)
                if following > start:
                    end = min(end, following)
        end = min(end, max(start, upper)) if upper > start else end
        rescale_words(line, start, end)
    return result


def asr_lines(segments: list[dict], duration: float, language: str, energy=None) -> list[dict]:
    lines = []
    for i, segment in enumerate(split_asr(segments, language)):
        start = max(0.0, min(duration, number(segment.get("start"))))
        end = max(start, min(duration, number(segment.get("end"), start)))
        line = {
            "id": f"lyr_{i + 1:03d}",
            "start": round(start, 3),
            "end": round(end, 3),
            "text": str(segment.get("text") or ""),
            "translation": "",
            "words": deepcopy(segment.get("words") or []),
            "source": "asr",
            "confidence": round(max(0.0, min(1.0, number(segment.get("confidence"), 0.5))), 3),
            "locked": False,
        }
        lines.append(line)
    lines = finalize(lines, duration, energy)
    return annotate(lines, language=language, annotation="none")


def review(lines: list[dict], duration: float) -> dict:
    issues = []
    previous_end = 0.0
    for index, line in enumerate(lines):
        lid = str(line.get("id") or index)
        start, end = number(line.get("start"), -1), number(line.get("end"), -1)
        if not str(line.get("text") or "").strip():
            issues.append({"id": lid, "type": "missing_text", "message": "缺少歌詞文字"})
        if start < 0 or end <= start or end > duration + 0.01:
            issues.append({"id": lid, "type": "invalid_time", "message": "字幕時間無效"})
        if index and start < previous_end - 0.001:
            issues.append({"id": lid, "type": "overlap", "message": "字幕時間重疊"})
        if number(line.get("confidence"), 0) < 0.5:
            issues.append({"id": lid, "type": "low_confidence", "message": "辨識或對齊信心較低"})
        words = line.get("words") or []
        if any(w.get("reading_uncertain") for w in words if isinstance(w, dict)):
            issues.append({"id": lid, "type": "reading", "message": "請確認標音"})
        previous_end = end
    return {"valid": not any(i["type"] in {"missing_text", "invalid_time", "overlap"} for i in issues), "count": len(lines), "issues": issues}


def preserve_locked(generated: list[dict], existing: list[dict]) -> list[dict]:
    locked = [
        deepcopy(line) for line in existing
        if isinstance(line, dict) and (line.get("locked") or line.get("manual") or line.get("edited") or line.get("source") == "manual")
    ]
    if not locked:
        return generated
    result = deepcopy(generated)
    for fixed in locked:
        start, end = number(fixed.get("start")), number(fixed.get("end"))
        kept = []
        for line in result:
            a, b = number(line.get("start")), number(line.get("end"))
            overlap = max(0.0, min(end, b) - max(start, a))
            same_id = fixed.get("id") and line.get("id") == fixed.get("id") and line.get("text") == fixed.get("text")
            if same_id or (overlap > 0 and overlap >= 0.5 * max(0.001, min(end - start, b - a))):
                continue
            if a < start < b:
                rescale_words(line, a, start)
            elif a < end < b:
                rescale_words(line, end, b)
            kept.append(line)
        kept.append(fixed)
        result = sorted(kept, key=lambda line: number(line.get("start")))
    used: set[str] = {str(line.get("id")) for line in locked}
    counter = 1
    locked_objects = {id(line) for line in result if line in locked}
    for line in result:
        if id(line) in locked_objects:
            continue
        lid = str(line.get("id") or "")
        if not lid or lid in used:
            while f"lyr_{counter:03d}" in used:
                counter += 1
            lid = f"lyr_{counter:03d}"
            line["id"] = lid
        used.add(lid)
    return result
