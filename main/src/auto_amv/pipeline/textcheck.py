from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled

TEXT_CHECK_VERSION = 3

_MAX_SCORE = 0.86
# k-means fits its centers on one pixel out of every 4x4 cell.
_KMEANS_STEP = 4
# Quantized colors covering less than this share of the frame are too sparse for a plate.
_QUANT_MIN_SHARE = 0.0015

_shared = threading.local()


def _gray(bgr: np.ndarray) -> np.ndarray:
    """Grayscale of bgr, reused while the same frame is being scored. Do not modify in place."""
    entry = getattr(_shared, "entry", None)
    if entry is not None and entry[0] is bgr:
        return entry[1]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _hsv(bgr: np.ndarray) -> np.ndarray:
    """HSV of bgr, reused while the same frame is being scored. Do not modify in place."""
    entry = getattr(_shared, "entry", None)
    if entry is not None and entry[0] is bgr:
        return entry[2]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def frame_text_score(frame: np.ndarray) -> float:
    check_cancelled()
    if frame is None or frame.size == 0:
        return 0.0
    score = _score_resized(frame)
    if frame.shape[1] > 1280 and score < _MAX_SCORE:
        height = max(1, int(round(frame.shape[0] * 1280 / frame.shape[1])))
        score = max(score, _score_resized(cv2.resize(frame, (1280, height), interpolation=cv2.INTER_AREA)))
    return round(score, 4)


def _score_resized(frame: np.ndarray) -> float:
    cv2.setRNGSeed(0)
    small = cv2.resize(frame, (640, 360))
    _shared.entry = (
        small,
        cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(small, cv2.COLOR_BGR2HSV),
    )
    try:
        return _score_small(small)
    finally:
        _shared.entry = None


def _score_small(small: np.ndarray) -> float:
    # Rules run from the highest score down, so the first hit is final.
    if (
        _dark_slogan_count(small) >= 5
        or _shirt_slogan(small)
        or _light_slogan(small)
        or _dark_letter_row(small)
        or _light_letter_row(small)
        or _vertical_caption(small)
        or _form_page(small)
        or _black_brush_glyph(small)
        or _outlined_brush_title(small)
        or _handwritten_card(small)
        or _poster_columns(small)
        or _clipboard_card(small)
        or _edge_shop_sign(small)
        or _flyer_sheet(small)
        or _box_labels(small)
        or _yellow_caption(small)
        or _letterbox_subtitle(small)
        or _white_brush_caption(small)
        or _red_label_case(small)
        or _note_card(small)
        or _phone_message(small)
        or _open_poster(small)
        or _yellow_ink_sign(small)
        or _wall_letters(small)
        or _apron_slogan(small)
        or _license_plate(small)
        or _edge_banner(small)
        or _can_label(small)
    ):
        return _MAX_SCORE
    if _name_tag_hit(small):
        return 0.84
    if _subtitle_band(small):
        return 0.83
    for find_plates in (_color_plates, _quant_plates):
        for plate in find_plates(small):
            if _plate_has_text(small, plate) or _soft_text_plate(small, plate):
                return 0.82
    return 0.0


def frame_has_text(frame: np.ndarray, threshold: float = 0.72) -> bool:
    return frame_text_score(frame) >= threshold


def scene_text_flags(frames: list[np.ndarray], threshold: float = 0.72) -> dict[str, Any]:
    if not frames:
        return {"text_score": 0.0, "has_text": False}
    scores = [frame_text_score(frame) for frame in frames]
    peak = max(scores)
    hits = sum(1 for score in scores if score >= threshold)
    return {
        "text_score": round(float(peak), 4),
        "has_text": bool(peak >= threshold or hits >= 2),
    }


def _kmeans_sample(bgr: np.ndarray) -> np.ndarray:
    """Take one pixel per cell, shifting the column on each row to avoid aliasing."""
    step = _KMEANS_STEP
    rows, cols = bgr.shape[0] // step, bgr.shape[1] // step
    if rows * cols < 700:
        return bgr.reshape(-1, 3)
    cells = bgr[: rows * step, : cols * step].reshape(rows, step, cols, step, 3)
    offsets = np.arange(rows) % step
    return cells[np.arange(rows), step // 2, :, offsets].reshape(-1, 3)


def _nearest_center(bgr: np.ndarray, centers: np.ndarray) -> np.ndarray:
    blue, green, red = (np.ascontiguousarray(bgr[:, :, i], dtype=np.float32) for i in range(3))
    labels = np.zeros(blue.shape, dtype=np.uint8)
    best = None
    for index, (cb, cg, cr) in enumerate(centers.astype(np.float32)):
        dist = (blue - cb) ** 2 + (green - cg) ** 2 + (red - cr) ** 2
        if best is None:
            best = dist
            continue
        closer = dist < best
        np.copyto(best, dist, where=closer)
        np.copyto(labels, index, where=closer)
    return labels


def _color_plates(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    cv2.setRNGSeed(0)
    height, width = bgr.shape[:2]
    sample = np.ascontiguousarray(_kmeans_sample(bgr), dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(sample, 7, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = _nearest_center(bgr, centers)
    plates: list[tuple[int, int, int, int]] = []
    for cluster in range(7):
        mask = (labels == cluster).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            area = float(cv2.contourArea(contour))
            frac = (box_w * box_h) / float(width * height)
            if box_w < 52 or box_h < 28:
                continue
            if frac < 0.012 or frac > 0.24:
                continue
            if area / float(max(box_w * box_h, 1)) < 0.55:
                continue
            ratio = box_w / float(box_h)
            if ratio < 0.55 or ratio > 4.8:
                continue
            plates.append((int(x), int(y), int(box_w), int(box_h)))
    return plates


def _plate_has_text(frame: np.ndarray, plate: tuple[int, int, int, int]) -> bool:
    x, y, width, height = plate
    roi = frame[y : y + height, x : x + width]
    if roi.size == 0 or _looks_like_grid(roi):
        return False
    if _color_gap(frame, plate) < 70:
        return False
    busy, peak = _busy_rows(roi)
    if peak < 10 or busy < 0.12 or busy > 0.84:
        return False
    if _glyph_row_count(roi) < 4:
        return False
    return True


def _quant_plates(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = bgr.shape[:2]
    # 255 // 28 == 9, so each channel has 10 levels.
    quant = (bgr // 28).astype(np.int32)
    key = quant[:, :, 0] + quant[:, :, 1] * 10 + quant[:, :, 2] * 100
    counts = np.bincount(key.ravel(), minlength=1000)
    min_pixels = max(1, int(_QUANT_MIN_SHARE * width * height))
    plates: list[tuple[int, int, int, int]] = []
    for color in np.flatnonzero(counts >= min_pixels):
        mask = (key == color).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            frac = (box_w * box_h) / float(width * height)
            if box_w < 56 or box_h < 28 or frac < 0.015 or frac > 0.32:
                continue
            if cv2.contourArea(contour) < 0.62 * box_w * box_h:
                continue
            ratio = box_w / float(box_h)
            if ratio < 0.55 or ratio > 4.6:
                continue
            roi = bgr[y : y + box_h, x : x + box_w]
            if _letter_blob_count(roi) < 4:
                continue
            plates.append((int(x), int(y), int(box_w), int(box_h)))
    return plates


def _dark_letter_row(bgr: np.ndarray) -> bool:
    return _letter_row(bgr, dark_background=True)


def _light_letter_row(bgr: np.ndarray) -> bool:
    return _letter_row(bgr, dark_background=False)


def _letter_row(bgr: np.ndarray, dark_background: bool) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    red = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= (70 if dark_background else 60))
    ).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    items: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if dark_background:
            if not (7 <= box_h <= 28 and 3 <= box_w <= 32 and area >= 12):
                continue
        elif not (14 <= box_h <= 70 and 5 <= box_w <= 55 and area >= 24):
            continue
        fill = area / float(max(box_w * box_h, 1))
        if dark_background and not (0.15 <= fill <= 0.9):
            continue
        if not dark_background and not (0.12 <= fill <= 0.85):
            continue
        items.append((x, y, box_w, box_h))
    min_group = 4 if dark_background else 3
    for item in items:
        center = item[1] + item[3] / 2.0
        group = [
            other
            for other in items
            if abs((other[1] + other[3] / 2.0) - center) <= (6 if dark_background else 12)
            and abs(other[3] - item[3]) <= (6 if dark_background else 16)
        ]
        if len(group) < min_group:
            continue
        group = sorted(group, key=lambda other: other[0])
        cleaned = [group[0]]
        for other in group[1:]:
            if other[0] >= cleaned[-1][0] + cleaned[-1][2] - 2:
                cleaned.append(other)
        if len(cleaned) < min_group:
            continue
        x0 = cleaned[0][0]
        x1 = cleaned[-1][0] + cleaned[-1][2]
        y0 = min(other[1] for other in cleaned)
        y1 = max(other[1] + other[3] for other in cleaned)
        span = x1 - x0
        if dark_background and not (36 <= span <= 260):
            continue
        if not dark_background and not (50 <= span <= 240):
            continue
        if dark_background:
            gaps = [
                cleaned[index + 1][0] - (cleaned[index][0] + cleaned[index][2])
                for index in range(len(cleaned) - 1)
            ]
            if gaps and (min(gaps) < -2 or max(gaps) > 28):
                continue
        pad = 6 if dark_background else 8
        ya, yb = max(0, y0 - pad), min(gray.shape[0], y1 + pad)
        xa, xb = max(0, x0 - pad), min(gray.shape[1], x1 + pad)
        roi = gray[ya:yb, xa:xb]
        mask = red[ya:yb, xa:xb] > 0
        if roi.size == 0 or not np.any(~mask):
            continue
        background = float(np.median(roi[~mask]))
        if dark_background and background <= 95:
            return True
        if not dark_background and background >= 140:
            return True
    return False


def _light_slogan(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    mask = ((((hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 70))).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    items: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if box_h < 14 or box_h > 90 or box_w < 6 or box_w > 70:
            continue
        fill = area / float(max(box_w * box_h, 1))
        if 0.15 <= fill <= 0.95:
            items.append((x, y, box_w, box_h))
    frame_h, frame_w = gray.shape
    for item in items:
        center = item[1] + item[3] / 2.0
        group = [
            other
            for other in items
            if abs((other[1] + other[3] / 2.0) - center) <= 12 and abs(other[3] - item[3]) <= 16
        ]
        if len(group) < 5:
            continue
        x0 = min(other[0] for other in group)
        x1 = max(other[0] + other[2] for other in group)
        y0 = min(other[1] for other in group)
        y1 = max(other[1] + other[3] for other in group)
        if not (70 <= x1 - x0 <= 420):
            continue
        local = gray[max(0, y0 - 6) : min(frame_h, y1 + 6), max(0, x0 - 6) : min(frame_w, x1 + 6)]
        if local.size and float(np.mean(local)) >= 110:
            return True
    return False


def _soft_text_plate(frame: np.ndarray, plate: tuple[int, int, int, int]) -> bool:
    x, y, width, height = plate
    roi = frame[y : y + height, x : x + width]
    if roi.size == 0 or _looks_like_grid(roi):
        return False
    if _color_gap(frame, plate) < 60:
        return False
    busy, peak = _busy_rows(roi)
    return peak >= 16 and 0.18 <= busy <= 0.75 and _glyph_row_count(roi) >= 4


def _shirt_slogan(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    mask = ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 80) & (gray < 230)).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    items: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if box_h < 9 or box_h > 40 or box_w < 4 or box_w > 40:
            continue
        fill = area / float(max(box_w * box_h, 1))
        if 0.2 <= fill <= 0.9:
            items.append((x, y, box_w, box_h))
    frame_h, frame_w = gray.shape
    for item in items:
        center = item[1] + item[3] / 2.0
        group = [
            other
            for other in items
            if abs((other[1] + other[3] / 2.0) - center) <= 10 and abs(other[3] - item[3]) <= 10
        ]
        if len(group) < 5:
            continue
        group = sorted(group, key=lambda other: other[0])
        cleaned = [group[0]]
        for other in group[1:]:
            if other[0] >= cleaned[-1][0] + cleaned[-1][2] + 1:
                cleaned.append(other)
        if len(cleaned) < 5:
            continue
        heights = [other[3] for other in cleaned]
        if max(heights) - min(heights) > 8:
            continue
        x0 = min(other[0] for other in cleaned)
        x1 = max(other[0] + other[2] for other in cleaned)
        y0 = min(other[1] for other in cleaned)
        y1 = max(other[1] + other[3] for other in cleaned)
        if not (55 <= x1 - x0 <= 260):
            continue
        local = gray[max(0, y0 - 10) : min(frame_h, y1 + 10), max(0, x0 - 10) : min(frame_w, x1 + 10)]
        if local.size and float(np.mean(local)) <= 90:
            return True
    return False


def _subtitle_band(bgr: np.ndarray) -> bool:
    height, width = bgr.shape[:2]
    gray = _gray(bgr)[int(height * 0.78) :, :]
    bright = gray >= 210
    dark = gray <= 70
    outlined = bright & cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    count, _, stats, _ = cv2.connectedComponentsWithStats(outlined.astype(np.uint8) * 255, 8)
    items = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if 7 <= box_h <= 26 and 3 <= box_w <= 30 and area >= 10:
            items.append((x, y, box_w, box_h))
    if len(items) < 6:
        return False
    centers = [item[1] + item[3] / 2.0 for item in items]
    median = float(np.median(centers))
    aligned = [item for item, center in zip(items, centers) if abs(center - median) <= 6]
    if len(aligned) < 6:
        return False
    span = max(item[0] + item[2] for item in aligned) - min(item[0] for item in aligned)
    return span >= width * 0.28


def _name_tag_hit(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    light = cv2.inRange(gray, 175, 255)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    for contour in contours:
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if box_w < 22 or box_h < 14 or box_w > 120 or box_h > 70:
            continue
        if box_w / float(box_h) < 1.15 or box_w / float(box_h) > 3.8:
            continue
        if cv2.contourArea(contour) < 0.55 * box_w * box_h:
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        if roi.size == 0 or float(np.std(roi)) < 28:
            continue
        dark_ratio = float(np.mean(roi < 90))
        if dark_ratio < 0.08 or dark_ratio > 0.55:
            continue
        busy, peak = _busy_rows(bgr[y : y + box_h, x : x + box_w])
        if peak >= 6 and busy >= 0.18:
            return True
        if x < 0 or y < 0 or x + box_w > width or y + box_h > height:
            continue
    return False


def _dark_slogan_count(bgr: np.ndarray) -> int:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    mask = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 80) & (gray < 230)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    items: list[tuple[int, int, int, int]] = []
    frame_h, frame_w = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if box_h < 9 or box_h > 36 or box_w < 4 or box_w > 40:
            continue
        fill = area / float(max(box_w * box_h, 1))
        if 0.2 <= fill <= 0.88:
            items.append((x, y, box_w, box_h))
    for item in items:
        center = item[1] + item[3] / 2.0
        group = [
            other
            for other in items
            if abs((other[1] + other[3] / 2.0) - center) <= 5 and abs(other[3] - item[3]) <= 6
        ]
        if len(group) < 5:
            continue
        x0 = min(other[0] for other in group)
        x1 = max(other[0] + other[2] for other in group)
        y0 = min(other[1] for other in group)
        y1 = max(other[1] + other[3] for other in group)
        span = x1 - x0
        if span < 55 or span > 0.42 * frame_w:
            continue
        local = gray[max(0, y0 - 10) : min(frame_h, y1 + 10), max(0, x0 - 10) : min(frame_w, x1 + 10)]
        if local.size and float(np.mean(local)) <= 95:
            return len(group)
    return 0


def _glyph_row_count(roi: np.ndarray) -> int:
    """Count a row of separated, similarly sized glyphs inside a candidate plate."""
    if roi.size == 0:
        return 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    best = 0
    for flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, 15, 4)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        items: list[tuple[int, int, int, int]] = []
        for index in range(1, count):
            x, y, box_w, box_h, area = [int(value) for value in stats[index]]
            if box_h < max(8, int(0.22 * height)) or box_h > int(0.92 * height):
                continue
            if box_w < 3 or box_w > int(0.55 * width):
                continue
            fill = area / float(max(box_w * box_h, 1))
            if 0.16 <= fill <= 0.88:
                items.append((x, y, box_w, box_h))
        for item in items:
            center = item[1] + item[3] / 2.0
            group = [
                other
                for other in items
                if abs((other[1] + other[3] / 2.0) - center) <= max(3, item[3] * 0.35)
                and abs(other[3] - item[3]) <= max(3, item[3] * 0.4)
            ]
            group = sorted(group, key=lambda other: other[0])
            cleaned: list[tuple[int, int, int, int]] = []
            for other in group:
                if cleaned and other[0] < cleaned[-1][0] + cleaned[-1][2] - 1:
                    continue
                if cleaned and other[0] - (cleaned[-1][0] + cleaned[-1][2]) > max(18, item[3]):
                    best = max(best, len(cleaned))
                    cleaned = [other]
                    continue
                cleaned.append(other)
            best = max(best, len(cleaned))
    return best


def _letter_blob_count(roi: np.ndarray) -> int:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    best = 0
    for flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        mask = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, 15, 4)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        items = []
        for index in range(1, count):
            x, y, box_w, box_h, area = [int(value) for value in stats[index]]
            if box_h < max(6, int(0.12 * height)) or box_h > int(0.85 * height):
                continue
            if box_w < 3 or box_w > int(0.7 * width):
                continue
            fill = area / float(max(box_w * box_h, 1))
            if 0.14 <= fill <= 0.9:
                items.append((x, y, box_w, box_h))
        for item in items:
            center = item[1] + item[3] / 2.0
            group = [
                other
                for other in items
                if abs((other[1] + other[3] / 2.0) - center) <= max(4, item[3] * 0.5)
                and abs(other[3] - item[3]) <= max(4, item[3] * 0.55)
            ]
            best = max(best, len(group))
    return best


def _busy_rows(roi: np.ndarray) -> tuple[float, int]:
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    values = np.count_nonzero(binary[:, 1:] != binary[:, :-1], axis=1)
    if values.size == 0:
        return 0.0, 0
    return float(np.mean(values >= 8)), int(values.max())


def _looks_like_grid(roi: np.ndarray) -> bool:
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 50, 140)
    return _regular_peaks(edges.mean(axis=0)) and _regular_peaks(edges.mean(axis=1))


def _regular_peaks(signal: np.ndarray) -> bool:
    if signal.size < 8:
        return False
    threshold = float(np.mean(signal) + 0.7 * np.std(signal))
    indexes = [
        index
        for index in range(1, len(signal) - 1)
        if signal[index] >= threshold and signal[index] >= signal[index - 1] and signal[index] >= signal[index + 1]
    ]
    if len(indexes) < 4:
        return False
    gaps = np.diff(indexes)
    return float(np.std(gaps) / max(float(np.mean(gaps)), 1.0)) < 0.32


def _vertical_caption(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    red = (
        ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 166))
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 70)
    ).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    items: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (48 <= box_h <= 110 and 14 <= box_w <= 100 and area >= 160):
            continue
        fill = area / float(max(box_w * box_h, 1))
        if not (0.22 <= fill <= 0.72):
            continue
        mask = (labels == index).astype(np.uint8)
        rim = (cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0) & (mask == 0)
        if not np.any(rim):
            continue
        white = float(np.mean((gray[rim] >= 180) & (hsv[:, :, 1][rim] <= 80)))
        if white < 0.18:
            continue
        items.append((x, y, box_w, box_h))
    for item in items:
        center = item[0] + item[2] / 2.0
        column = [other for other in items if abs((other[0] + other[2] / 2.0) - center) <= 28]
        column = sorted(column, key=lambda other: other[1])
        cleaned: list[tuple[int, int, int, int]] = []
        for other in column:
            if not cleaned or other[1] >= cleaned[-1][1] + cleaned[-1][3] - 8:
                cleaned.append(other)
        if len(cleaned) < 3:
            continue
        top = cleaned[0][1]
        bottom = cleaned[-1][1] + cleaned[-1][3]
        if bottom - top < 170:
            continue
        left = min(other[0] for other in cleaned)
        right = max(other[0] + other[2] for other in cleaned)
        if right - left > 130:
            continue
        if left <= 80 or right >= 550:
            return True
    return False


def _form_page(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    paper = float(np.mean(gray >= 175))
    if paper < 0.76:
        return False
    edges = cv2.Canny(gray, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=70, maxLineGap=10)
    segments: list[tuple[float, float, float]] = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = [int(value) for value in line]
            angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
            if angle > 90:
                angle = 180 - angle
            length = float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
            if length >= 80 and angle <= 30:
                segments.append((angle, (y1 + y2) / 2.0, length))
    if len(segments) < 10:
        return False
    if sum(1 for item in segments if item[2] >= 180) < 28:
        return False
    modal = float(np.median([item[0] for item in segments]))
    rows: list[float] = []
    for _, ypos, _ in sorted((item for item in segments if abs(item[0] - modal) <= 6), key=lambda item: item[1]):
        if not rows or ypos - rows[-1] >= 8:
            rows.append(ypos)
    bright = (gray >= 175).astype(np.uint8)
    near = cv2.dilate(bright, np.ones((5, 5), np.uint8))
    ink = ((gray <= 130) & (near > 0) & (gray < 175)).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    small = 0
    for index in range(1, count):
        box_w, box_h, area = int(stats[index][2]), int(stats[index][3]), int(stats[index][4])
        if 6 <= box_h <= 28 and 3 <= box_w <= 36 and 8 <= area <= 400:
            small += 1
    return len(rows) >= 18 and small >= 30


def _black_brush_glyph(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    if float(np.mean(gray >= 200)) < 0.16:
        return False
    dark = (gray <= 50).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        frac = (box_w * box_h) / float(height * width)
        fill = area / float(max(box_w * box_h, 1))
        if box_w < 120 or box_h < 120 or not (0.08 <= frac <= 0.30) or not (0.16 <= fill <= 0.40):
            continue
        if x <= 1 or y <= 1 or x + box_w >= width - 1 or y + box_h >= height - 1:
            continue
        roi_gray = gray[y : y + box_h, x : x + box_w]
        roi_hsv = hsv[y : y + box_h, x : x + box_w]
        mask = roi_gray <= 50
        if not np.any(mask) or float(np.median(roi_hsv[:, :, 1][mask])) > 40:
            continue
        pad = 8
        y0, y1 = max(0, y - pad), min(height, y + box_h + pad)
        x0, x1 = max(0, x - pad), min(width, x + box_w + pad)
        band = hsv[y0:y1, x0:x1]
        purple = (band[:, :, 0] >= 115) & (band[:, :, 0] <= 170) & (band[:, :, 1] >= 35)
        if float(np.mean(purple)) > 0.10:
            continue
        surround = gray[y0:y1, x0:x1]
        outside = np.ones(surround.shape, np.uint8)
        outside[y - y0 : y - y0 + box_h, x - x0 : x - x0 + box_w] = 0
        if not np.any(outside):
            continue
        if float(np.median(surround[outside > 0])) >= 185:
            return True
    return False


def _outlined_brush_title(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    bright = ((gray >= 205) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
    dark = (gray <= 70).astype(np.uint8) * 255
    ink = ((bright > 0) & (cv2.dilate(dark, np.ones((7, 7), np.uint8)) > 0)).astype(np.uint8) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    glyphs: list[tuple[int, int, int, int, float]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (40 <= box_h <= 140 and 20 <= box_w <= 140 and area >= 140):
            continue
        fill = area / float(max(box_w * box_h, 1))
        center = y + box_h / 2.0
        if fill <= 0.22 and 70 <= center <= 260:
            glyphs.append((x, y, box_w, box_h, center))
    if len(glyphs) < 4 or float(np.median(hsv[90:270, :, 1])) < 58:
        return False
    for seed in glyphs:
        row = [item for item in glyphs if abs(item[4] - seed[4]) <= 16]
        if len(row) < 4:
            continue
        span = max(item[0] + item[2] for item in row) - min(item[0] for item in row)
        if span >= 240:
            return True
    return False


def _handwritten_card(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    if float(np.mean(gray >= 190)) < 0.25:
        return False
    ink = (gray <= 80).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    strokes: list[tuple[float, float]] = []
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (18 <= box_h <= 70 and 8 <= box_w <= 70 and area >= 40):
            continue
        pad = 4
        y0, y1 = max(0, y - pad), min(height, y + box_h + pad)
        x0, x1 = max(0, x - pad), min(width, x + box_w + pad)
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0 or float(np.mean(roi >= 180)) < 0.65:
            continue
        strokes.append((x + box_w / 2.0, y + box_h / 2.0))
    if len(strokes) < 4:
        return False
    for stroke in strokes:
        column = [other for other in strokes if abs(other[0] - stroke[0]) <= 36]
        if len(column) >= 4:
            return True
    return False


def _poster_columns(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    mask = (
        (hsv[:, :, 0] >= 115)
        & (hsv[:, :, 0] <= 170)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 35)
        & (hsv[:, :, 2] <= 190)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    columns = 0
    for index in range(1, count):
        _, _, box_w, box_h, area = [int(value) for value in stats[index]]
        if box_h >= 100 and 40 <= box_w <= 110 and area >= 3500 and box_h / float(max(box_w, 1)) >= 1.5:
            columns += 1
    return columns >= 3


def _edge_shop_sign(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    mask = ((hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 90)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (70 <= box_w <= 190 and 90 <= box_h <= 190):
            continue
        frac = (box_w * box_h) / float(width * height)
        if not (0.03 <= frac <= 0.12):
            continue
        if area / float(max(box_w * box_h, 1)) < 0.48:
            continue
        if not (x <= 8 or y <= 8 or x + box_w >= width - 8 or y + box_h >= height - 8):
            continue
        roi_gray = gray[y : y + box_h, x : x + box_w]
        roi_hsv = hsv[y : y + box_h, x : x + box_w]
        if float(np.median(roi_hsv[:, :, 1])) < 40:
            continue
        edges = cv2.Canny(roi_gray, 60, 140)
        if float(np.mean(edges > 0)) > 0.09:
            continue
        letters = ((roi_gray >= 190) & (roi_hsv[:, :, 1] <= 90)).astype(np.uint8) * 255
        letter_count, _, letter_stats, _ = cv2.connectedComponentsWithStats(letters, 8)
        blobs: list[tuple[int, int, int, int]] = []
        for letter in range(1, letter_count):
            box_x, box_y, blob_w, blob_h, blob_area = [int(value) for value in letter_stats[letter]]
            if 12 <= blob_h <= 72 and 5 <= blob_w <= 48 and blob_area >= 20:
                blobs.append((box_x, box_y, blob_w, blob_h))
        if len(blobs) < 3:
            continue
        for seed in blobs:
            row = [
                blob
                for blob in blobs
                if abs((blob[1] + blob[3] / 2.0) - (seed[1] + seed[3] / 2.0)) <= 14
            ]
            if len(row) < 3:
                continue
            span = max(blob[0] + blob[2] for blob in row) - min(blob[0] for blob in row)
            if span >= 36:
                return True
    return False


def _clipboard_card(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    light = (gray >= 190).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(light, 8)
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (42 <= box_w <= 90 and 80 <= box_h <= 150 and 1.4 <= box_h / float(max(box_w, 1)) <= 2.4):
            continue
        if area / float(max(box_w * box_h, 1)) < 0.6:
            continue
        center = x + box_w / 2.0
        if not (220 <= center <= 420 and 60 <= y <= 180):
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        ink = float(np.mean(roi <= 110))
        red = float(
            np.mean(
                ((hsv[y : y + box_h, x : x + box_w, 0] <= 14) | (hsv[y : y + box_h, x : x + box_w, 0] >= 166))
                & (hsv[y : y + box_h, x : x + box_w, 1] >= 60)
            )
        )
        pad = 4
        y0, y1 = max(0, y - pad), min(height, y + box_h + pad)
        x0, x1 = max(0, x - pad), min(width, x + box_w + pad)
        band = gray[y0:y1, x0:x1]
        outside = np.ones(band.shape, np.uint8)
        outside[y - y0 : y - y0 + box_h, x - x0 : x - x0 + box_w] = 0
        if not np.any(outside):
            continue
        border = float(np.mean(band[outside > 0] <= 100))
        if 0.03 <= ink <= 0.2 and red >= 0.02 and border >= 0.35:
            return True
    return False


def _flyer_sheet(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    red = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 50)
    ).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    glyphs = 0
    centers: list[float] = []
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (48 <= box_h <= 120 and 36 <= box_w <= 140 and area >= 700):
            continue
        fill = area / float(max(box_w * box_h, 1))
        if not (0.28 <= fill <= 0.78):
            continue
        roi = labels[y : y + box_h, x : x + box_w] == index
        inverse = (~roi).astype(np.uint8)
        hole_count, _, hole_stats, _ = cv2.connectedComponentsWithStats(inverse, 4)
        holes = 0
        for hole in range(1, hole_count):
            hx, hy, hw, hh, ha = [int(value) for value in hole_stats[hole]]
            if hx > 0 and hy > 0 and hx + hw < box_w and hy + hh < box_h and ha >= 12:
                holes += 1
        if holes < 2:
            continue
        y0, y1 = max(0, y - 8), min(height, y + box_h + 8)
        x0, x1 = max(0, x - 8), min(width, x + box_w + 8)
        if float(np.median(gray[y0:y1, x0:x1])) < 150:
            continue
        glyphs += 1
        centers.append(x + box_w / 2.0)
    if glyphs < 2:
        return False
    return max(centers) - min(centers) >= 36


def _box_labels(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    ink = (gray <= 90).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    glyphs: list[tuple[int, int, int, int]] = []
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (14 <= box_h <= 32 and 10 <= box_w <= 30 and area >= 40):
            continue
        fill = area / float(max(box_w * box_h, 1))
        if not (0.25 <= fill <= 0.62):
            continue
        y0, y1 = max(0, y - 5), min(height, y + box_h + 5)
        x0, x1 = max(0, x - 5), min(width, x + box_w + 5)
        median = float(np.median(gray[y0:y1, x0:x1]))
        if not (85 <= median <= 150):
            continue
        glyphs.append((x, y, box_w, box_h))
    for seed in glyphs:
        column = [
            glyph
            for glyph in glyphs
            if abs((glyph[0] + glyph[2] / 2.0) - (seed[0] + seed[2] / 2.0)) <= 6
        ]
        if len(column) < 3:
            continue
        column = sorted(column, key=lambda glyph: glyph[1])
        gaps = [
            column[index + 1][1] - (column[index][1] + column[index][3])
            for index in range(len(column) - 1)
        ]
        if any(gap < 2 or gap > 30 for gap in gaps):
            continue
        span = column[-1][1] + column[-1][3] - column[0][1]
        if span >= 48:
            return True
    return False


def _yellow_caption(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    yellow = (
        (hsv[:, :, 0] >= 18)
        & (hsv[:, :, 0] <= 42)
        & (hsv[:, :, 1] >= 60)
        & (hsv[:, :, 2] >= 110)
    ).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (70 <= box_w <= 280 and 16 <= box_h <= 70 and box_w / float(max(box_h, 1)) >= 2.2):
            continue
        if area / float(max(box_w * box_h, 1)) < 0.55:
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        ink = (roi <= 120).astype(np.uint8) * 255
        glyph_count, _, glyph_stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        glyphs = 0
        for glyph in range(1, glyph_count):
            glyph_w, glyph_h, glyph_area = [int(value) for value in glyph_stats[glyph][2:5]]
            if glyph_area >= 18 and glyph_h >= 7 and glyph_w <= 28:
                glyphs += 1
        if glyphs >= 4:
            return True
    return False


def _letterbox_subtitle(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    means = gray.mean(axis=1)
    content = np.where(means > 12)[0]
    if content.size < 40:
        return False
    top, bottom = int(content[0]), int(content[-1])
    if top < 18 or bottom > gray.shape[0] - 18:
        return False
    if float(means[: max(top - 2, 1)].mean()) > 8 or float(means[min(bottom + 3, gray.shape[0] - 1) :].mean()) > 8:
        return False
    band = gray[max(top, bottom - 24) : max(top + 1, bottom - 6), :]
    if band.size == 0:
        return False
    bright = band >= 180
    count = int(bright.sum())
    cols = np.where(bright.any(axis=0))[0]
    if cols.size == 0:
        return False
    span = int(cols[-1] - cols[0])
    return 20 <= count <= 220 and 20 <= span <= 200


def _white_brush_caption(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    height, width = gray.shape
    y0 = int(height * 0.62)
    band = gray[y0:, :]
    if float(np.median(band)) > 90:
        return False
    bright = (band >= 165).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    items: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (12 <= box_h <= 70 and 5 <= box_w <= 70 and area >= 30):
            continue
        fill = area / float(max(box_w * box_h, 1))
        if not (0.12 <= fill <= 0.92):
            continue
        y1, y2 = max(0, y - 4), min(band.shape[0], y + box_h + 4)
        x1, x2 = max(0, x - 4), min(width, x + box_w + 4)
        local = band[y1:y2, x1:x2]
        if local.size == 0 or float(np.median(local)) > 100 or float(np.mean(local <= 90)) < 0.40:
            continue
        items.append((x, y, box_w, box_h))
    for seed in items:
        center = seed[1] + seed[3] / 2.0
        row = [
            other
            for other in items
            if abs((other[1] + other[3] / 2.0) - center) <= 14 and abs(other[3] - seed[3]) <= 28
        ]
        if len(row) < 5:
            continue
        span = max(item[0] + item[2] for item in row) - min(item[0] for item in row)
        if span >= 110:
            return True
    return False


def _red_label_case(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    red = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 60)
    ).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    height, width = gray.shape
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (80 <= box_h <= 150 and 38 <= box_w <= 80 and box_h >= box_w * 1.3 and area >= 0.55 * box_w * box_h):
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        ink = float(np.mean(roi <= 70))
        if not (0.05 <= ink <= 0.40):
            continue
        y0, y1 = max(0, y - 16), min(height, y + box_h + 16)
        x0, x1 = max(0, x - 24), min(width, x + box_w + 24)
        around = gray[y0:y1, x0:x1]
        if float(np.median(around)) >= 200 and float(np.mean(around >= 180)) >= 0.50:
            return True
    return False


def _note_card(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    height, width = gray.shape
    paper = (gray >= 205).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(paper, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        frac = (box_w * box_h) / float(height * width)
        if not (0.025 <= frac <= 0.16 and 70 <= box_w <= 280 and 50 <= box_h <= 200):
            continue
        if area < 0.62 * box_w * box_h:
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        if float(np.median(roi)) < 200:
            continue
        ink = (roi <= 155).astype(np.uint8) * 255
        glyph_count, _, glyph_stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        glyphs = 0
        rows: set[int] = set()
        for glyph in range(1, glyph_count):
            glyph_w, glyph_h, glyph_area = [int(value) for value in glyph_stats[glyph][2:5]]
            if 4 <= glyph_h <= 22 and 2 <= glyph_w <= 28 and 6 <= glyph_area <= 280:
                glyphs += 1
                rows.add(int(glyph_stats[glyph][1]) // 12)
        if glyphs >= 14 and len(rows) >= 3:
            return True
    return False


def _phone_message(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    if float(np.mean(gray >= 210)) < 0.60:
        return False
    if float(np.mean(gray <= 40)) > 0.01 or float(hsv[:, :, 1].mean()) > 36:
        return False
    header = hsv[:56, :, :]
    blue = (
        (header[:, :, 0] >= 90)
        & (header[:, :, 0] <= 130)
        & (header[:, :, 1] >= 25)
        & (header[:, :, 2] >= 70)
    )
    if float(np.mean(blue)) < 0.18:
        return False
    ink = ((gray >= 115) & (gray <= 200)).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    glyphs: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if 7 <= box_h <= 28 and 3 <= box_w <= 32 and area >= 10:
            glyphs.append((x, y, box_w, box_h))
    if len(glyphs) < 20:
        return False
    bands: set[int] = set()
    for glyph in glyphs:
        center = glyph[1] + glyph[3] / 2.0
        row = [other for other in glyphs if abs((other[1] + other[3] / 2.0) - center) <= 12]
        if len(row) >= 5:
            bands.add(int(center // 16))
    return len(bands) >= 3


def _open_poster(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    yellow = (
        (hsv[:, :, 0] >= 20)
        & (hsv[:, :, 0] <= 34)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 160)
    ).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (34 <= box_w <= 120 and 46 <= box_h <= 140 and box_h >= box_w and area >= 700):
            continue
        if area < 0.35 * box_w * box_h:
            continue
        roi = hsv[y : y + box_h, x : x + box_w]
        pale = ((roi[:, :, 1] <= 45) & (roi[:, :, 2] >= 200)).astype(np.uint8) * 255
        glyph_count, _, glyph_stats, _ = cv2.connectedComponentsWithStats(pale, 8)
        glyphs: list[tuple[float, float]] = []
        for glyph in range(1, glyph_count):
            glyph_x, glyph_y, glyph_w, glyph_h, glyph_area = [int(value) for value in glyph_stats[glyph]]
            if glyph_area >= 20 and 12 <= glyph_h <= 40 and 8 <= glyph_w <= 36:
                glyphs.append((glyph_x + glyph_w / 2.0, glyph_y + glyph_h / 2.0))
        if len(glyphs) < 3:
            continue
        xs = [item[0] for item in glyphs]
        ys = [item[1] for item in glyphs]
        if max(xs) - min(xs) <= 40 and max(ys) - min(ys) >= 20:
            return True
    return False


def _yellow_ink_sign(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    yellow = (
        (hsv[:, :, 0] >= 18)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] >= 60)
        & (hsv[:, :, 2] >= 140)
    ).astype(np.uint8) * 255
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (34 <= box_w <= 120 and 46 <= box_h <= 140 and box_h >= box_w and area >= 700):
            continue
        if area < 0.60 * box_w * box_h:
            continue
        roi_gray = gray[y : y + box_h, x : x + box_w]
        roi_hsv = hsv[y : y + box_h, x : x + box_w]
        ink = (
            (roi_gray <= 140)
            | (
                (roi_hsv[:, :, 1] >= 40)
                & ((roi_hsv[:, :, 0] < 18) | (roi_hsv[:, :, 0] > 36))
            )
        ).astype(np.uint8) * 255
        glyph_count, _, glyph_stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        centers: list[float] = []
        for glyph in range(1, glyph_count):
            glyph_y, glyph_w, glyph_h, glyph_area = (
                int(glyph_stats[glyph][1]),
                int(glyph_stats[glyph][2]),
                int(glyph_stats[glyph][3]),
                int(glyph_stats[glyph][4]),
            )
            if 12 <= glyph_h <= 48 and 8 <= glyph_w <= 40 and glyph_area >= 24:
                centers.append(glyph_y + glyph_h / 2.0)
        if len(centers) >= 4 and max(centers) - min(centers) >= 24:
            return True
    return False


def _wall_letters(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    if float(np.median(gray)) < 200 or float(np.mean(gray >= 200)) < 0.40:
        return False
    mask = ((gray <= 200) & (hsv[:, :, 1] <= 110)).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    letters: list[tuple[int, int, int, int, bool]] = []
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (80 <= box_h <= 160 and 28 <= box_w <= 120 and 800 <= area <= 9000):
            continue
        if x <= 4 or x + box_w >= gray.shape[1] - 4:
            continue
        fill = area / float(max(box_w * box_h, 1))
        if not (0.28 <= fill <= 0.70):
            continue
        roi = (labels[y : y + box_h, x : x + box_w] == index).astype(np.uint8)
        inverted = (1 - roi) * 255
        hole_count, _, hole_stats, _ = cv2.connectedComponentsWithStats(inverted, 8)
        holes = 0
        for hole in range(1, hole_count):
            hx, hy, hw, hh, hole_area = [int(value) for value in hole_stats[hole]]
            if hx > 0 and hy > 0 and hx + hw < box_w and hy + hh < box_h and hole_area >= 20:
                holes += 1
        letters.append((x, y, box_w, box_h, holes == 1))
    for item in letters:
        if not item[4] or item[3] < 100:
            continue
        center = item[0] + item[2] / 2.0
        others = [
            other
            for other in letters
            if other is not item
            and abs((other[0] + other[2] / 2.0) - center) >= 40
            and abs((other[1] + other[3] / 2.0) - (item[1] + item[3] / 2.0)) <= 36
            and abs(other[3] - item[3]) <= 40
        ]
        if others:
            return True
    return False


def _apron_slogan(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    blue = (
        (hsv[:, :, 0] >= 90)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 40)
        & (hsv[:, :, 2] >= 60)
    ).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(blue, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (36 <= box_w <= 90 and 95 <= box_h <= 140 and 1800 <= area <= 8000):
            continue
        roi = hsv[y : y + box_h, x : x + box_w]
        red = (
            ((roi[:, :, 0] <= 12) | (roi[:, :, 0] >= 168))
            & (roi[:, :, 1] >= 60)
            & (roi[:, :, 2] >= 60)
        ).astype(np.uint8) * 255
        blob_count, _, blob_stats, _ = cv2.connectedComponentsWithStats(red, 8)
        blobs = 0
        rows: dict[int, int] = {}
        for blob in range(1, blob_count):
            blob_w, blob_h, blob_area = [int(value) for value in blob_stats[blob][2:5]]
            if 5 <= blob_h <= 22 and 3 <= blob_w <= 24 and blob_area >= 8:
                blobs += 1
                row = int(blob_stats[blob][1]) // 8
                rows[row] = rows.get(row, 0) + 1
        strong_rows = sum(1 for count_in_row in rows.values() if count_in_row >= 3)
        if blobs >= 6 and strong_rows >= 2 and len(rows) <= 3:
            return True
    return False


def _license_plate(bgr: np.ndarray) -> bool:
    gray = _gray(bgr)
    hsv = _hsv(bgr)
    height, width = gray.shape
    light = (gray >= 120).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(light, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if y < int(height * 0.55):
            continue
        cropped = x <= 2 or x + box_w >= width - 2
        if cropped:
            if not (36 <= box_w <= 70 and 22 <= box_h <= 44 and area >= 0.40 * box_w * box_h):
                continue
            aspect = box_w / float(max(box_h, 1))
            if not (1.3 <= aspect <= 2.4):
                continue
        else:
            if not (50 <= box_w <= 110 and 16 <= box_h <= 46 and area >= 0.45 * box_w * box_h):
                continue
            aspect = box_w / float(max(box_h, 1))
            if not (1.8 <= aspect <= 3.6):
                continue
        roi = gray[y : y + box_h, x : x + box_w]
        dark_ratio = float(np.mean(roi < 90))
        median = float(np.median(roi))
        if float(np.std(roi)) < 35 or not (0.15 <= dark_ratio <= 0.55) or not (100 <= median <= 170):
            continue
        below = gray[min(height, y + box_h) : min(height, y + box_h + 8), x : x + box_w]
        if below.size == 0 or float(np.mean(below)) > 55:
            continue
        hue_roi = hsv[y : y + box_h, x : x + box_w]
        if float(np.mean(hue_roi[:, :, 1])) >= 18:
            bright = hue_roi[:, :, 2] >= 120
            if not np.any(bright):
                continue
            hue = float(np.mean(hue_roi[:, :, 0][bright]))
            if not (40 <= hue <= 110):
                continue
        inner = roi[2 : max(3, box_h - 2), 2 : max(3, box_w - 2)]
        if inner.size == 0:
            continue
        ink = inner < (80 if cropped else 70)
        columns = np.where(ink.sum(axis=0) >= (2 if cropped else 3))[0]
        if columns.size < (16 if cropped else 8):
            continue
        groups = 1
        for previous, current in zip(columns, columns[1:]):
            if current > previous + 1:
                groups += 1
        if groups >= (2 if cropped else 3):
            return True
    return False


def _edge_banner(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    height, width = gray.shape
    mask = (
        ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 25)
        & (hsv[:, :, 1] <= 90)
        & (hsv[:, :, 2] >= 190)
    ).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if box_h < 70 or not (12 <= box_w <= 40) or area < 400:
            continue
        if not (x <= 48 or x + box_w >= width - 48):
            continue
        roi = gray[y : y + box_h, x : x + box_w]
        light = (roi >= 245).astype(np.uint8) * 255
        letter_count, _, letter_stats, _ = cv2.connectedComponentsWithStats(light, 8)
        tops: list[int] = []
        for letter in range(1, letter_count):
            _, top, blob_w, blob_h, blob_area = [int(value) for value in letter_stats[letter]]
            if 6 <= blob_w <= 28 and 6 <= blob_h <= 28 and blob_area >= 24:
                tops.append(top)
        if len(tops) >= 3 and max(tops) - min(tops) >= 40:
            return True
    return False


def _can_label(bgr: np.ndarray) -> bool:
    hsv = _hsv(bgr)
    gray = _gray(bgr)
    height, width = gray.shape
    red = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165))
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 70)
    ).astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    for index in range(1, count):
        x, y, box_w, box_h, area = [int(value) for value in stats[index]]
        if not (28 <= box_w <= 70 and 18 <= box_h <= 42 and area >= 200):
            continue
        if area < 0.45 * box_w * box_h:
            continue
        x0 = max(0, x - 110)
        x1 = min(width, x + box_w + 20)
        y0 = max(0, y - 16)
        y1 = min(height, y + box_h + 70)
        roi_hsv = hsv[y0:y1, x0:x1]
        roi_gray = gray[y0:y1, x0:x1]
        if roi_hsv.size == 0:
            continue
        yellow = float(
            np.mean(
                (roi_hsv[:, :, 0] >= 18)
                & (roi_hsv[:, :, 0] <= 40)
                & (roi_hsv[:, :, 1] >= 50)
                & (roi_hsv[:, :, 2] >= 120)
            )
        )
        if yellow < 0.28:
            continue
        white = ((roi_gray >= 190) & (roi_hsv[:, :, 1] <= 80)).astype(np.uint8) * 255
        white_count, _, white_stats, _ = cv2.connectedComponentsWithStats(white, 8)
        badge_cx = x + box_w / 2.0
        for white_index in range(1, white_count):
            bx, by, bw, bh, ba = [int(value) for value in white_stats[white_index]]
            if ba < 350 or bw < 30 or bh < 30:
                continue
            fill = ba / float(bw * bh)
            aspect = bw / float(bh)
            if not (0.28 <= fill <= 0.52 and 0.75 <= aspect <= 1.25):
                continue
            if x0 + bx + bw / 2.0 <= badge_cx - 8:
                return True
    return False


def _color_gap(frame: np.ndarray, plate: tuple[int, int, int, int]) -> float:
    x, y, width, height = plate
    pad = 8
    y0, y1 = max(0, y - pad), min(frame.shape[0], y + height + pad)
    x0, x1 = max(0, x - pad), min(frame.shape[1], x + width + pad)
    roi = frame[y : y + height, x : x + width]
    surround = frame[y0:y1, x0:x1]
    mask = np.ones(surround.shape[:2], dtype=bool)
    mask[y - y0 : y - y0 + height, x - x0 : x - x0 + width] = False
    if not np.any(mask) or roi.size == 0:
        return 0.0
    return float(np.linalg.norm(roi.reshape(-1, 3).mean(axis=0) - surround[mask].mean(axis=0)))
