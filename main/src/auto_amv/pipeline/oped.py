from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.resources import scene_workers
from auto_amv.pipeline.probe import probe_media

logger = logging.getLogger(__name__)


def detect_content_windows(video_paths: list[Path], config: dict[str, Any]) -> list[dict[str, Any]]:
    settings = config.get("oped") or {}
    enabled = bool(settings.get("enabled", True))
    infos = [probe_media(path) for path in video_paths]
    windows = []
    samples = []
    for path, info in zip(video_paths, infos):
        duration = float(info.get("duration") or 0.0)
        method = "creditless" if is_creditless_source(path) else "none"
        windows.append(_full_window(path, duration, method))
        samples.append(None)

    if not enabled:
        return windows

    min_duration = float(settings.get("min_duration", 180))
    min_content = float(settings.get("min_content_sec", 20))
    long_indexes = []
    for index, info in enumerate(infos):
        duration = float(info.get("duration") or 0.0)
        if is_creditless_source(video_paths[index]):
            windows[index] = _full_window(video_paths[index], duration, "creditless")
        elif duration >= min_duration:
            long_indexes.append(index)
        else:
            windows[index] = _full_window(video_paths[index], duration, "short")
    if not long_indexes:
        return windows

    interval = max(0.5, float(settings.get("sample_interval", 1.0)))
    head_scan = float(settings.get("head_scan_sec", 180))
    tail_scan = float(settings.get("tail_scan_sec", 260))
    similarity = float(settings.get("similarity", 0.92))
    head_pad = float(settings.get("head_pad_sec", 36))
    recap_pad = float(settings.get("recap_pad_sec", 12))
    title_scan = float(settings.get("title_scan_sec", 70))
    tail_pad = float(settings.get("tail_pad_sec", 0.8))
    pre_ed_pad = float(settings.get("pre_ed_pad_sec", 0.5))
    ending_lookback = float(settings.get("ending_lookback_sec", 16.0))
    fallback_head = float(settings.get("fallback_head_sec", 140))
    fallback_tail = float(settings.get("fallback_tail_sec", 180))
    min_shared = float(settings.get("min_shared_sec", 20))

    def sample(index: int) -> dict[str, Any]:
        return _sample_video(
            video_paths[index],
            float(infos[index]["duration"]),
            interval=interval,
            head_scan=head_scan,
            tail_scan=tail_scan,
        )

    workers = min(4, len(long_indexes), scene_workers(config))
    if workers > 1:
        with ThreadPoolExecutor(workers, thread_name_prefix="amv-oped") as pool:
            futures = [pool.submit(copy_context().run, sample, index) for index in long_indexes]
            try:
                for index, future in zip(long_indexes, futures):
                    samples[index] = future.result()
            finally:
                for future in futures:
                    future.cancel()
    else:
        for index in long_indexes:
            samples[index] = sample(index)

    shared_op_end = 0.0
    shared_ed_starts: dict[int, float] = {}
    if len(long_indexes) >= 2:
        shared_op_end = _shared_prefix_end(
            [samples[index] for index in long_indexes],
            similarity=similarity,
            min_shared=min_shared,
        )
        shared_ed_starts = _shared_tail_starts(
            {index: samples[index] for index in long_indexes},
            similarity=similarity,
            min_shared=min_shared,
        )

    for index, path in enumerate(video_paths):
        duration = float(infos[index].get("duration") or 0.0)
        if index not in long_indexes:
            if windows[index].get("method") != "creditless":
                windows[index] = _full_window(path, duration, "short")
            continue
        sample = samples[index] or {}
        method_parts = []
        if shared_op_end >= min_shared:
            start = shared_op_end
            method_parts.append("shared_op")
        else:
            start = min(fallback_head, max(0.0, duration * 0.18))
            method_parts.append("fallback_head")

        if shared_op_end >= min_shared:
            start = max(start, shared_op_end + head_pad)
        logo_end = _first_logo_cluster_end(sample.get("head") or [], max(0.0, start - head_pad), start + title_scan)
        if logo_end is not None:
            start = max(start, logo_end + recap_pad)
            method_parts.append("title")

        letterbox_start = _letterbox_start(sample.get("tail") or [], duration)
        shared_ed = shared_ed_starts.get(index)
        if letterbox_start is not None:
            end = letterbox_start
            method_parts.append("letterbox_ed")
        elif shared_ed is not None:
            end = shared_ed
            method_parts.append("shared_ed")
        else:
            end = max(start + 30.0, duration - fallback_tail)
            method_parts.append("fallback_tail")
        bumper_start = _ending_bumper_start(sample.get("tail") or [], end, ending_lookback)
        if bumper_start is not None and bumper_start < end:
            end = bumper_start
            method_parts.append("ending_card")
        ed_start = end
        end = end - tail_pad - pre_ed_pad
        start = max(0.0, min(start, duration))
        end = max(start + 8.0, min(duration, end))
        if end - start < min_content:
            windows[index] = _full_window(path, duration, "untrimmed")
            continue
        windows[index] = {
            "path": str(path),
            "duration": round(duration, 3),
            "start": round(start, 3),
            "end": round(end, 3),
            "op_end": round(shared_op_end, 3) if shared_op_end else round(start, 3),
            "ed_start": round(ed_start, 3),
            "method": "+".join(method_parts),
        }
        logger.info(
            "內容區間 %s: %.1f-%.1f / %.1f (%s)",
            path.name,
            windows[index]["start"],
            windows[index]["end"],
            duration,
            windows[index]["method"],
        )
    return windows


def clip_scenes_to_window(
    scenes: list[dict[str, Any]],
    start: float,
    end: float,
    min_length: float = 0.6,
) -> list[dict[str, Any]]:
    clipped: list[dict[str, Any]] = []
    for scene in scenes:
        scene_start = max(float(scene["start_time"]), float(start))
        scene_end = min(float(scene["end_time"]), float(end))
        if scene_end - scene_start < min_length:
            continue
        item = dict(scene)
        item["start_time"] = round(scene_start, 3)
        item["end_time"] = round(scene_end, 3)
        item["duration"] = round(scene_end - scene_start, 3)
        clipped.append(item)
    for index, scene in enumerate(clipped):
        scene["id"] = index
    return clipped


def is_creditless_source(path: Path) -> bool:
    name = path.stem.lower()
    markers = ("ncop", "nced", "creditless", "noncredit", "non-credit", "nc版", "無字幕", "无字幕")
    if any(marker in name for marker in markers):
        return True
    return re.search(r"(^|[^a-z0-9])nc([^a-z0-9]|$)", name) is not None


def _full_window(path: Path, duration: float, method: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "duration": round(duration, 3),
        "start": 0.0,
        "end": round(duration, 3),
        "op_end": 0.0,
        "ed_start": round(duration, 3),
        "method": method,
    }


def _sample_video(
    video_path: Path,
    duration: float,
    interval: float,
    head_scan: float,
    tail_scan: float,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"unable to open video: {video_path.name}")
    head_limit = min(duration, head_scan)
    tail_begin = max(0.0, duration - tail_scan)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
        head = _sample_range(capture, fps, 0.0, head_limit, interval)
        if tail_begin > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, tail_begin * 1000.0)
        tail = _sample_range(capture, fps, tail_begin, duration, interval, use_capture_time=True)
    finally:
        capture.release()
    return {"duration": duration, "head": head, "tail": tail}


def _sample_range(
    capture: cv2.VideoCapture,
    fps: float,
    start: float,
    end: float,
    interval: float,
    use_capture_time: bool = False,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    next_time = start
    frame_index = int(round(start * max(fps, 1.0)))
    while True:
        timestamp = (
            float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if use_capture_time
            else frame_index / max(fps, 1.0)
        )
        if timestamp > end + interval:
            break
        if timestamp + 1e-3 >= next_time:
            check_cancelled()
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            samples.append(_frame_sample(max(timestamp, start), frame))
            next_time += interval
        elif not capture.grab():
            break
        frame_index += 1
        if not use_capture_time and frame_index / max(fps, 1.0) > end + interval:
            break
    return samples


def _frame_sample(timestamp: float, frame: np.ndarray) -> dict[str, Any]:
    small = cv2.resize(frame, (160, 90))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return {
        "time": round(float(timestamp), 3),
        "hist": hist,
        "logo": _logo_ratio(frame),
        "letterbox": _is_letterbox(frame),
        "mean": float(np.mean(gray)),
        "dark": float(np.mean(gray < 40)),
        "bright": float(np.mean(gray > 210)),
    }


def _logo_ratio(frame: np.ndarray) -> float:
    small = cv2.resize(frame, (320, 180))
    blue, green, red = cv2.split(small)
    mask = (red > 160) & (green < 90) & (blue < 90)
    return float(np.mean(mask))


def _is_letterbox(frame: np.ndarray) -> bool:
    height = frame.shape[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    top = gray[: max(8, int(height * 0.05)), :]
    bottom = gray[-max(10, int(height * 0.08)) :, :]
    middle = gray[int(height * 0.30) : int(height * 0.70), :]
    top_mean = float(np.mean(top))
    bottom_mean = float(np.mean(bottom))
    middle_mean = float(np.mean(middle))
    bottom_std = float(np.std(bottom))
    bar_mean = (top_mean + bottom_mean) / 2.0
    return (
        bar_mean >= 160.0
        and bottom_mean >= 180.0
        and bottom_std <= 60.0
        and abs(top_mean - bottom_mean) <= 90.0
        and middle_mean <= bar_mean - 50.0
    )


def _shared_prefix_end(samples: list[Optional[dict[str, Any]]], similarity: float, min_shared: float) -> float:
    heads = [item.get("head") or [] for item in samples if item]
    if len(heads) < 2:
        return 0.0
    count = min(len(item) for item in heads)
    last_shared = 0.0
    shared_run = 0.0
    for index in range(count):
        score = _median_similarity([heads[video][index]["hist"] for video in range(len(heads))])
        timestamp = float(heads[0][index]["time"])
        if score >= similarity:
            last_shared = timestamp
            shared_run = timestamp
        elif shared_run >= min_shared:
            break
    if last_shared < min_shared:
        return 0.0
    return last_shared + 1.0


def _shared_tail_starts(
    samples: dict[int, Optional[dict[str, Any]]],
    similarity: float,
    min_shared: float,
) -> dict[int, float]:
    usable = {index: item for index, item in samples.items() if item and item.get("tail")}
    if len(usable) < 2:
        return {}
    indexes = list(usable)
    min_len = min(len(usable[index]["tail"]) for index in indexes)
    shared_flags = []
    times = []
    for offset in range(min_len):
        hists = [usable[index]["tail"][offset]["hist"] for index in indexes]
        shared_flags.append(_median_similarity(hists) >= similarity)
        times.append(float(usable[indexes[0]]["tail"][offset]["time"]))
    run = 0
    first_shared = None
    for offset, flag in enumerate(shared_flags):
        if flag:
            if first_shared is None:
                first_shared = offset
            run += 1
        else:
            if first_shared is not None and run >= max(3, int(min_shared)):
                break
            first_shared = None
            run = 0
    if first_shared is None:
        return {}

    starts: dict[int, float] = {}
    for index in indexes:
        join_time = None
        join_run = 0
        for offset in range(first_shared, min_len):
            if not shared_flags[offset]:
                join_run = 0
                join_time = None
                continue
            template = _majority_hist([usable[item]["tail"][offset]["hist"] for item in indexes])
            score = float(
                cv2.compareHist(
                    usable[index]["tail"][offset]["hist"],
                    template,
                    cv2.HISTCMP_CORREL,
                )
            )
            if score >= similarity:
                if join_time is None:
                    join_time = float(usable[index]["tail"][offset]["time"])
                join_run += 1
                if join_run >= 4:
                    starts[index] = join_time
                    break
            else:
                join_run = 0
                join_time = None
        if index not in starts:
            starts[index] = times[first_shared]
    return starts


def _majority_hist(hists: list[np.ndarray]) -> np.ndarray:
    if len(hists) == 1:
        return hists[0]
    best_index = 0
    best_score = float("-inf")
    for index, hist in enumerate(hists):
        scores = [
            float(cv2.compareHist(hist, other, cv2.HISTCMP_CORREL))
            for other_index, other in enumerate(hists)
            if other_index != index
        ]
        score = float(np.median(scores)) if scores else 0.0
        if score > best_score:
            best_score = score
            best_index = index
    return hists[best_index]


def _median_similarity(hists: list[np.ndarray]) -> float:
    scores = []
    for left in range(len(hists)):
        for right in range(left + 1, len(hists)):
            scores.append(float(cv2.compareHist(hists[left], hists[right], cv2.HISTCMP_CORREL)))
    if not scores:
        return 0.0
    return float(np.median(scores))


def _first_logo_cluster_end(samples: list[dict[str, Any]], start: float, end: float) -> Optional[float]:
    cluster_end = None
    in_cluster = False
    gap = 0
    for sample in samples:
        timestamp = float(sample["time"])
        if timestamp < start or timestamp > end:
            continue
        is_logo = float(sample.get("logo") or 0.0) >= 0.08
        if is_logo:
            in_cluster = True
            cluster_end = timestamp
            gap = 0
        elif in_cluster:
            gap += 1
            if gap > 2:
                break
    return cluster_end


def _is_ending_bumper(sample: dict[str, Any]) -> bool:
    if float(sample.get("logo") or 0.0) >= 0.08:
        return True
    mean = float(sample.get("mean") or 0.0)
    dark = float(sample.get("dark") or 0.0)
    bright = float(sample.get("bright") or 0.0)
    if mean >= 210.0 and bright >= 0.75:
        return True
    if dark >= 0.85 and bright >= 0.05 and mean < 40.0:
        return True
    return False


def _is_black_hold(sample: dict[str, Any]) -> bool:
    return float(sample.get("dark") or 0.0) >= 0.98 and float(sample.get("bright") or 0.0) <= 0.005


def _ending_bumper_start(
    samples: list[dict[str, Any]],
    ed_start: float,
    lookback: float,
) -> Optional[float]:
    window = [
        sample
        for sample in samples
        if ed_start - lookback <= float(sample["time"]) < ed_start - 0.05
    ]
    bumper_start = None
    for sample in reversed(window):
        if _is_ending_bumper(sample) or (bumper_start is not None and _is_black_hold(sample)):
            bumper_start = float(sample["time"])
            continue
        if bumper_start is not None:
            break
    return bumper_start


def _letterbox_start(samples: list[dict[str, Any]], duration: float) -> Optional[float]:
    run = 0
    start = None
    for sample in samples:
        if sample.get("letterbox"):
            if start is None:
                start = float(sample["time"])
            run += 1
            if run >= 4:
                return start
        else:
            run = 0
            start = None
    if start is not None and duration - start >= 20:
        return start
    return None
