"""Find on-screen text with PP-OCRv6 and decide whether a shot should be avoided.

Recognized characters are used only while judging a frame. Stored samples keep geometry and flags.
"""
from __future__ import annotations

import logging
import math
import unicodedata
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline import inference

logger = logging.getLogger(__name__)
METHOD = "ppocr"
LONG_SIDE, SHORT_SIDE = 800, 448
PIXEL_THRESHOLD, BOX_THRESHOLD, UNCLIP = 0.2, 0.45, 1.4
MAX_BOXES = 12
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Limits for text that may stay in a shot.
MAX_HEIGHT, MAX_AREA, MAX_COUNT, MAX_WIDTH, MAX_BAND = 0.06, 0.015, 3, 0.25, 0.003
STRONG_HEIGHT, STRONG_AREA = 0.10, 0.03
DEFAULT_BAND = (0.15, 0.78, 0.85, 0.95)
SCORE_SMALL, SCORE_AVOID, SCORE_STRONG = 0.3, 0.8, 1.0

CREDITS = (
    "監督", "监督", "制作", "製作", "作画", "作畫", "撮影", "摄影", "攝影", "美術", "美术", "編集", "剪輯",
    "音響", "音响", "脚本", "劇本", "シリーズ構成", "キャラクターデザイン", "プロデューサ", "プロデュース",
    "アニメーション", "原画", "原畫", "演出", "絵コンテ", "委員会", "委員會", "委员会", "動画検査", "動画チェック",
    "仕上げ", "仕上検査", "色彩設計", "色彩设定", "色指定", "美術設定", "音楽制作", "録音", "音響効果", "配給",
    "企画", "原作", "総作画", "サブキャラ", "メカニックデザイン", "プロップデザイン", "設定協力", "宣伝",
    "director", "producer", "dubbing", "storyboard", "animation", "screenplay", "executive", "key animat",
    "art design", "sound design", "music by", "written by", "edited by", "casting",
)
_CREDIT_KEYS = tuple(word.replace(" ", "") for word in CREDITS)


def sample_times(start: float, end: float) -> list[float]:
    """Five samples per shot, and about one every two seconds in long shots."""
    span = max(end - start, 0.0)
    count = int(min(15, max(5, math.ceil(span / 2.0))))
    return [start + span * (0.08 + 0.84 * i / (count - 1)) for i in range(count)]


def input_size(width: int, height: int) -> tuple[int, int]:
    if width >= height * 1.2:
        return LONG_SIDE, SHORT_SIDE
    if height >= width * 1.2:
        return SHORT_SIDE, LONG_SIDE
    return 608, 608


def prepare(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = cv2.resize(frame, size).astype(np.float32) / 255.0
    return ((image - MEAN) / STD).transpose(2, 0, 1)


def find_boxes(prob: np.ndarray) -> list[dict[str, Any]]:
    """DB post-processing. Geometry is normalized to the frame."""
    height, width = prob.shape
    mask = (prob > PIXEL_THRESHOLD).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours[:500]:
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 3:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        region = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(region, [contour.reshape(-1, 2) - [x, y]], 1)
        score = cv2.mean(prob[y:y + bh, x:x + bw], region)[0]
        if score < BOX_THRESHOLD:
            continue
        grow = w * h * UNCLIP / (2 * (w + h))
        w, h = w + 2 * grow, h + 2 * grow
        points = cv2.boxPoints(((cx, cy), (w, h), angle))
        x0, y0 = np.clip(points.min(0), 0, [width, height])
        x1, y1 = np.clip(points.max(0), 0, [width, height])
        boxes.append({"rect": [float(x0 / width), float(y0 / height), float(x1 / width), float(y1 / height)],
                      "height": float(min(w, h) / height), "area": float(min(1.0, w * h / (width * height))),
                      "score": float(score), "points": points / [width, height]})
    return sorted(boxes, key=lambda b: -b["area"])


def crop(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    p = (np.asarray(points) * [width, height]).astype(np.float32)
    p = p[np.argsort(p[:, 0])]
    left, right = p[:2][np.argsort(p[:2, 1])], p[2:][np.argsort(p[2:, 1])]
    quad = np.array([left[0], right[0], right[1], left[1]], np.float32)
    w = int(max(4, np.linalg.norm(quad[0] - quad[1])))
    h = int(max(4, np.linalg.norm(quad[0] - quad[3])))
    matrix = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def variants(piece: np.ndarray) -> list[np.ndarray]:
    """Vertical text is read both rotated and as upright squares laid side by side."""
    h, w = piece.shape[:2]
    if h <= 1.5 * w:
        return [piece]
    parts = [cv2.resize(q, (48, 48)) for q in np.array_split(piece, max(2, round(h / w)))]
    return [np.rot90(piece), np.hstack(parts)]


def load_charset(path) -> list[str]:
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with open(path, encoding="utf-8") as handle:
        chars = yaml.load(handle, Loader=loader)["PostProcess"]["character_dict"]
    return ["", *[str(c) for c in chars], " "]


def ctc_decode(output: np.ndarray, charset: list[str]) -> tuple[str, float]:
    ids = output.argmax(1)
    keep = (ids != 0) & np.concatenate(([True], ids[1:] != ids[:-1]))
    if not keep.any():
        return "", 0.0
    text = "".join(charset[i] if i < len(charset) else "" for i in ids[keep])
    return text, float(output.max(1)[keep].mean())


def char_count(text: str) -> int:
    return sum(1 for c in text if unicodedata.category(c)[0] in "LN")


def confirmed(text: str, confidence: float, detected: float, height: float) -> bool:
    """Whether recognition supports a detected box. Faces and patterns often fool the detector."""
    if height > 0.8:
        return False
    n = char_count(text)
    if n >= 3:
        return confidence >= 0.75 or (n >= 4 and confidence >= 0.65 and detected >= 0.85)
    if n == 2:
        return confidence >= 0.85
    return n == 1 and confidence >= 0.95 and detected >= 0.85 and height >= 0.1


def is_credit(text: str) -> bool:
    squeezed = text.lower().replace(" ", "")
    return any(word in squeezed for word in _CREDIT_KEYS)


class TextDetector:
    def __init__(self, detector, recognizer, charset: list[str]):
        self.detector, self.recognizer, self.charset = detector, recognizer, charset
        recognizer.cpu_batch = 4

    @property
    def device(self) -> str:
        return self.detector.device

    def close(self) -> None:
        self.detector.close()
        self.recognizer.close()

    def recognize(self, pieces: list[np.ndarray]) -> list[tuple[str, float]]:
        widths = [int(min(640, max(16, 48 * p.shape[1] / p.shape[0]))) for p in pieces]
        results: list[tuple[str, float]] = [("", 0.0)] * len(pieces)
        # Pieces of similar width share a batch; fixed buckets avoid re-tuning on the GPU.
        buckets: dict[int, list[int]] = {}
        for i, w in enumerate(widths):
            buckets.setdefault(320 if w <= 320 else 480 if w <= 480 else 640, []).append(i)
        for bucket, members in buckets.items():
            # The output spans about 18000 characters per step, so wide pieces need smaller batches.
            step = max(1, 2560 // bucket) if self.recognizer.device == "cuda" else 4
            for at in range(0, len(members), step):
                group = members[at:at + step]
                batch = np.zeros((len(group), 3, 48, bucket), np.float32)
                for row, i in enumerate(group):
                    image = cv2.resize(np.ascontiguousarray(pieces[i]), (widths[i], 48)).astype(np.float32)
                    batch[row, :, :, :widths[i]] = (image / 127.5 - 1.0).transpose(2, 0, 1)
                for i, output in zip(group, self.recognizer.run(batch, check_cancelled)):
                    results[i] = ctc_decode(output, self.charset)
        return results

    def scan(self, frames: list[np.ndarray]) -> list[dict[str, Any]]:
        """Confirmed boxes of each frame, without the recognized characters."""
        if not frames:
            return []
        size = input_size(frames[0].shape[1], frames[0].shape[0])
        found: list[list[dict[str, Any]]] = []
        for at in range(0, len(frames), 16):
            batch = np.stack([prepare(f, size) for f in frames[at:at + 16]])
            for prob in self.detector.run(batch, check_cancelled):
                found.append([b for b in find_boxes(prob[0])[:MAX_BOXES] if b["height"] <= 0.8])
        pieces, owners = [], []
        for f, boxes in enumerate(found):
            for b, box in enumerate(boxes):
                for piece in variants(crop(frames[f], box["points"])):
                    pieces.append(piece)
                    owners.append((f, b))
        best: dict[tuple[int, int], tuple[str, float]] = {}
        for owner, (text, conf) in zip(owners, self.recognize(pieces) if pieces else []):
            if owner not in best or conf > best[owner][1]:
                best[owner] = (text, conf)
        results = []
        for f, boxes in enumerate(found):
            kept, credit = [], False
            for b, box in enumerate(boxes):
                text, conf = best[(f, b)]
                if confirmed(text, conf, box["score"], box["height"]):
                    kept.append([round(v, 4) for v in (*box["rect"], box["height"], box["area"])])
                    credit = credit or is_credit(text)
            result: dict[str, Any] = {"boxes": kept}
            if kept:
                if credit:
                    result["credit"] = True
                gray = cv2.cvtColor(cv2.resize(frames[f], (320, 180)), cv2.COLOR_BGR2GRAY)
                if float((gray < 25).mean()) > 0.8:
                    # Any text on a black frame is a title or credit card.
                    result["card"] = True
            results.append(result)
        return results


def open_detector(config: Optional[dict[str, Any]]) -> Optional[TextDetector]:
    detector = inference.open_model("text_detect", config, fallback="規則式文字檢查")
    if detector is None:
        return None
    recognizer = inference.open_model("text_rec", config, fallback="規則式文字檢查")
    if recognizer is None:
        detector.close()
        return None
    try:
        return TextDetector(detector, recognizer, load_charset(recognizer.paths[1]))
    except Exception as exc:
        logger.warning("text charset unreadable (%s)", type(exc).__name__, extra={"report": True})
        inference.note("文字複核模型無法載入，已改用規則式文字檢查")
        detector.close()
        recognizer.close()
        return None


Band = tuple[float, float, float, float]


def subtitle_bands(config: Optional[dict[str, Any]]) -> tuple[Band, ...]:
    """Areas covered by subtitles. The default band applies unless the user moved them."""
    settings = (config or {}).get("subtitles")
    if not isinstance(settings, dict):
        return (DEFAULT_BAND,)
    try:
        size = float(settings.get("size") or 72) / 1080
        margin = float(settings.get("margin") if settings.get("margin") is not None else 72) / 1080
        two = settings.get("layout") in {"double", "bilingual"}
        gap = size * (2.15 if settings.get("annotation", "none") != "none" else 1.65)
        x, y = settings.get("x"), settings.get("y")
        rows = [r for r in (settings.get("rows") or []) if isinstance(r, dict)] if two else []
        moved = x is not None and y is not None
        custom = any(r.get("x") is not None or r.get("y") is not None for r in rows)
        align = settings.get("align") or "center"
        if not moved and not custom and not two and align == "center" and abs(margin - 72 / 1080) < 0.01 \
                and abs(size - 72 / 1080) < 0.01:
            return (DEFAULT_BAND,)
        center = float(y) if moved else 1.0 - margin - size * 0.6
        centers = [center]
        if two:
            centers = [center - gap / 2, center + gap / 2] if moved else [center - gap, center]
        bands = []
        for i, cy in enumerate(centers):
            row = rows[i] if i < len(rows) else {}
            cy = float(row["y"]) if row.get("y") is not None else cy
            side = row.get("align") or align
            anchor = row.get("x") if row.get("x") is not None else (float(x) if moved else None)
            if side == "left":
                left = float(anchor) if anchor is not None else 0.03
                right = left + 0.7
            elif side == "right":
                right = float(anchor) if anchor is not None else 0.97
                left = right - 0.7
            else:
                middle = float(anchor) if anchor is not None else 0.5
                left, right = middle - 0.35, middle + 0.35
            # Same proportions as the default band: more room above for readings.
            bands.append((max(0.0, left), max(0.0, cy - size * 1.7), min(1.0, right), min(1.0, cy + size * 0.85)))
        return tuple(bands)
    except (TypeError, ValueError):
        return (DEFAULT_BAND,)


def _overlap(box, band: Band) -> float:
    return max(0.0, min(box[2], band[2]) - max(box[0], band[0])) * max(0.0, min(box[3], band[3]) - max(box[1], band[1]))


def judge(sample: dict[str, Any], bands: tuple[Band, ...] = (DEFAULT_BAND,)) -> float:
    """0 for no text, SCORE_SMALL for tolerable text, SCORE_AVOID or SCORE_STRONG otherwise."""
    boxes = sample.get("boxes") or []
    if not boxes:
        return 0.0
    tallest = max(b[4] for b in boxes)
    area = sum(b[5] for b in boxes)
    if sample.get("credit") or tallest >= STRONG_HEIGHT or area >= STRONG_AREA:
        return SCORE_STRONG
    if (sample.get("card") or tallest >= MAX_HEIGHT or area >= MAX_AREA or len(boxes) > MAX_COUNT
            or any(b[2] - b[0] >= MAX_WIDTH for b in boxes)
            or any(sum(_overlap(b, band) for b in boxes) >= MAX_BAND for band in bands)):
        return SCORE_AVOID
    return SCORE_SMALL


def make_sample(stamp: float, result: dict[str, Any]) -> dict[str, Any]:
    sample: dict[str, Any] = {"t": round(stamp, 3), "s": judge(result)}
    if result.get("boxes"):
        sample["boxes"] = result["boxes"]
        for flag in ("credit", "card"):
            if result.get(flag):
                sample[flag] = True
    return sample


def summarize(samples: list[dict[str, Any]], bands: tuple[Band, ...] = (DEFAULT_BAND,)) -> dict[str, Any]:
    scores = [judge(s, bands) for s in samples]
    for sample, score in zip(samples, scores):
        sample["s"] = score
    peak = max(scores, default=0.0)
    hits = sum(1 for s in scores if s >= SCORE_AVOID)
    return {"text_score": peak, "has_text": bool(peak >= SCORE_STRONG or hits >= 2),
            "text_method": METHOD, "text_samples": samples}


def window_has_text(samples: list[dict[str, Any]], start: float, duration: float,
                    bands: tuple[Band, ...] = (DEFAULT_BAND,)) -> bool:
    """Look up stored samples. Each sample stands for the span halfway to its neighbours."""
    times = [float(s["t"]) for s in samples]
    end = start + max(duration, 0.0)
    for i, sample in enumerate(samples):
        if not sample.get("boxes"):
            continue
        left = (times[i - 1] + times[i]) / 2 if i else -math.inf
        right = (times[i] + times[i + 1]) / 2 if i + 1 < len(times) else math.inf
        if left < end and right > start and judge(sample, bands) >= SCORE_AVOID:
            return True
    return False


def _iou(a, b) -> float:
    inter = _overlap(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _in_corner(box) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (cx < 0.25 or cx > 0.75) and (cy < 0.2 or cy > 0.8) and box[5] < 0.05


def find_watermarks(per_scene: list[list[dict[str, Any]]]) -> list[list[float]]:
    """Boxes that sit in the same corner through much of the video."""
    if len(per_scene) < 8:
        return []
    clusters: list[list] = []  # [box, set of scenes]
    for index, samples in enumerate(per_scene):
        for sample in samples:
            for box in sample.get("boxes") or []:
                if not _in_corner(box):
                    continue
                for cluster in clusters:
                    if _iou(cluster[0], box) >= 0.5:
                        cluster[1].add(index)
                        break
                else:
                    if len(clusters) < 200:
                        clusters.append([box, {index}])
    needed = max(6, 0.3 * len(per_scene))
    return [box for box, seen in clusters if len(seen) >= needed]


def drop_watermarks(per_scene: list[list[dict[str, Any]]]) -> int:
    marks = find_watermarks(per_scene)
    if not marks:
        return 0
    for samples in per_scene:
        for sample in samples:
            boxes = sample.get("boxes")
            if not boxes:
                continue
            kept = [b for b in boxes if not any(_iou(b, m) >= 0.4 for m in marks)]
            if kept:
                sample["boxes"] = kept
            else:
                for key in ("boxes", "credit", "card"):
                    sample.pop(key, None)
    return len(marks)
