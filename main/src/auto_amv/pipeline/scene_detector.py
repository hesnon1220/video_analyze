from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.probe import probe_media

logger = logging.getLogger(__name__)

SCENE_DETECTION_VERSION = 2


@dataclass
class _Frame:
    time: float
    gray_hist: np.ndarray
    gray: np.ndarray
    rgb: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    hist: np.ndarray
    vector: np.ndarray


def detect_scenes(
    video_path: Path,
    config: dict[str, Any],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> list[dict[str, Any]]:
    from auto_amv.pipeline import inference

    if inference.feature_on(config, "transnet"):
        model = inference.open_model("transnet", config, fallback="基本場景偵測")
        if model is not None:
            try:
                modeled = model_scenes(model, video_path, config, start_time, end_time)
            finally:
                model.close()
            if modeled:
                return modeled
    return _histogram_scenes(video_path, config, start_time=start_time, end_time=end_time)


def analysis_window(video_path: Path, start_time: float = 0.0,
                    end_time: Optional[float] = None) -> tuple[float, float, float]:
    """(start, end, fps) of the range to analyze."""
    info = probe_media(video_path)
    duration = float(info["duration"] or 0.0)
    fps = float(info["fps"] or 24.0)
    if duration <= 0:
        raise ValueError(f"unable to read duration: {video_path.name}")
    window_start = max(0.0, float(start_time or 0.0))
    window_end = duration if end_time is None else min(duration, float(end_time))
    if window_end <= window_start:
        window_start, window_end = 0.0, duration
    return window_start, window_end, fps


def model_scenes(model, video_path: Path, config: dict[str, Any], start_time: float = 0.0,
                 end_time: Optional[float] = None, decoded=None) -> list[dict[str, Any]]:
    """Scenes found by TransNetV2, or an empty list when it failed."""
    from auto_amv.pipeline import shot_model

    window_start, window_end, _ = analysis_window(video_path, start_time, end_time)
    transitions = shot_model.detect(model, video_path, config, window_start, window_end, decoded)
    if transitions is None:
        return []
    return scenes_from_transitions(transitions, window_start, window_end, config, "transnet")


def _histogram(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def _resize(frame: np.ndarray, resize_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = resize_width / max(width, 1)
    return cv2.resize(frame, (resize_width, max(1, int(height * scale))))


def _features(frame: np.ndarray, time: float) -> _Frame:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(gray_hist, gray_hist)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    values = rgb.astype(np.float32) / 255.0
    mean = values.mean(axis=(0, 1))
    std = values.std(axis=(0, 1))
    histograms = []
    for channel in range(3):
        counts = np.bincount((rgb[..., channel] >> 4).ravel(), minlength=16).astype(np.float32)
        counts /= max(float(counts.sum()), 1.0)
        # Smooth neighboring bins so small shifts across a bin edge are not cuts.
        smoothed = counts * 0.5
        smoothed[1:] += counts[:-1] * 0.25
        smoothed[:-1] += counts[1:] * 0.25
        smoothed[0] += counts[0] * 0.25
        smoothed[-1] += counts[-1] * 0.25
        histograms.append(smoothed)
    hist = np.stack(histograms)
    small = cv2.resize(values, (16, 9), interpolation=cv2.INTER_AREA)
    vector = np.concatenate(
        [
            mean * 2.0,
            std * 1.5,
            np.cumsum(hist, axis=1).ravel() / 4.0,
            small.ravel() / np.sqrt(small.size / 3.0),
        ]
    ).astype(np.float32)
    return _Frame(time, gray_hist, gray, small, mean, std, hist, vector)


def _compare(left: _Frame, right: _Frame) -> dict[str, float]:
    gray_hist = float(cv2.compareHist(left.gray_hist, right.gray_hist, cv2.HISTCMP_BHATTACHARYYA))
    if left.gray.shape == right.gray.shape:
        gray_delta = float(np.mean(cv2.absdiff(left.gray, right.gray))) / 255.0
    else:
        gray_delta = float(np.mean(np.abs(left.rgb - right.rgb)))
    overlap = np.sum(np.sqrt(left.hist * right.hist), axis=1)
    color_hist = np.sqrt(np.clip(1.0 - overlap, 0.0, 1.0))
    mean_delta = np.abs(right.mean - left.mean)
    std_delta = np.abs(right.std - left.std)
    pixels = np.mean(np.abs(right.rgb - left.rgb), axis=2)
    spatial = float(np.mean(pixels))
    # 4 x 3 regions: a moving object usually affects only part of the image.
    regions = np.array(
        [float(np.mean(block)) for row in np.array_split(pixels, 3, axis=0) for block in np.array_split(row, 4, axis=1)]
    )
    coverage = float(np.mean(regions >= 0.06))
    hist_mean = float(np.mean(color_hist))
    hist_max = float(np.max(color_hist))
    color = (
        0.45 * float(np.max(mean_delta)) / 0.12
        + 0.20 * float(np.max(std_delta)) / 0.12
        + 0.35 * max(hist_mean, 0.75 * hist_max) / 0.32
    )
    # Spatial structure catches cuts between shots with similar palettes.
    structural = spatial / 0.14 if coverage >= 0.65 else 0.0
    score = max(color, min(structural, 1.6))
    return {
        "gray_hist": gray_hist,
        "gray_delta": gray_delta,
        "color_hist": hist_mean,
        "mean": float(np.max(mean_delta)),
        "std": float(np.max(std_delta)),
        "spatial": spatial,
        "coverage": coverage,
        "color": color,
        "score": score,
    }


def _distance(left: _Frame, right: _Frame) -> float:
    return float(np.linalg.norm(right.vector - left.vector))


def _flash_indexes(frames: list[_Frame], steps: list[float]) -> set[int]:
    """Find brief flashes and the return to the surrounding shot."""
    ignored: set[int] = set()
    count = len(frames)
    for index in range(1, count):
        if steps[index] < 0.35:
            continue
        before = frames[index - 1]
        jump = _distance(before, frames[index])
        if jump <= 1e-6:
            continue
        end = index + 1
        while end < count and frames[end].time - frames[index].time <= 0.5 + 1e-6:
            back = _distance(before, frames[end])
            if back <= max(0.08, jump * 0.30):
                ignored.update(range(index, end + 1))
                break
            end += 1
    return ignored


def _hard_cuts(
    frames: list[_Frame],
    threshold: float,
    sensitivity: float = 1.0,
) -> tuple[list[int], list[dict[str, float]], set[int]]:
    count = len(frames)
    comparisons: list[dict[str, float]] = [{}]
    for index in range(1, count):
        if index % 500 == 0:
            check_cancelled()
        comparisons.append(_compare(frames[index - 1], frames[index]))
    steps = [0.0] + [float(item["score"]) for item in comparisons[1:]]
    flashes = _flash_indexes(frames, steps)
    cuts: list[int] = []
    for index in range(1, count):
        if index % 500 == 0:
            check_cancelled()
        if index in flashes:
            continue
        previous, current = frames[index - 1], frames[index]
        item = comparisons[index]
        dt = max(current.time - previous.time, 1e-6)
        mean_slope = (current.mean - previous.mean) / dt
        std_slope = (current.std - previous.std) / dt

        neighbors = [
            steps[other]
            for other in range(max(1, index - 6), min(count, index + 7))
            if abs(other - index) >= 2
        ]
        baseline = float(np.median(neighbors)) if neighbors else 0.0
        deviation = float(np.median(np.abs(np.asarray(neighbors) - baseline))) if neighbors else 0.0
        adaptive = baseline + 2.5 * deviation

        legacy_hist = item["gray_hist"] >= threshold
        legacy_delta = item["gray_delta"] >= 0.18
        score = item["score"] * sensitivity

        # A cut remains visible after the transition; continuous motion is less abrupt.
        after = frames[min(count - 1, index + 1)]
        before = frames[max(0, index - 2)]
        persistent = _compare(before, after)["score"] * sensitivity
        spike = item["score"] >= max(0.0, adaptive * 1.65)

        color_cut = score >= 1.0 and spike and persistent >= 0.75
        # A strong single-channel shift can be diluted by the weighted average.
        channel_cut = (
            (item["mean"] * sensitivity >= 0.16 or item["std"] * sensitivity >= 0.18)
            and item["coverage"] >= 0.5
            and spike
            and persistent >= 0.75
        )
        derivative_cut = (
            (float(np.max(np.abs(mean_slope))) * dt >= 0.10 or float(np.max(np.abs(std_slope))) * dt >= 0.12)
            and item["color_hist"] >= 0.20
            and item["coverage"] >= 0.5
            and spike
            and persistent >= 0.8
        )
        # Preserve strong legacy detections, while rejecting motion-only pixel changes.
        strong_legacy = legacy_hist and (
            item["color"] >= 0.55 or item["coverage"] >= 0.65
        ) and (spike or item["score"] >= 1.8)
        motion_legacy = (
            legacy_delta
            and item["coverage"] >= 0.65
            and (spike or item["color"] >= 1.0)
            and persistent >= 0.65
        )
        if color_cut or channel_cut or derivative_cut or strong_legacy or motion_legacy:
            cuts.append(index)
    return cuts, comparisons, flashes


def _gradual_cuts(
    frames: list[_Frame],
    hard: list[int],
    comparisons: list[dict[str, float]],
    flashes: set[int],
    window_seconds: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> list[tuple[int, int, int]]:
    """Return (start, midpoint, end) sample indexes for sustained gradual transitions."""
    count = len(frames)
    if count < 5:
        return []
    deltas = [frames[index].time - frames[index - 1].time for index in range(1, count)]
    interval = float(np.median(deltas)) if deltas else 1.0 / 6.0
    interval = max(interval, 1e-3)
    rates = [0.0] + [
        _distance(frames[index - 1], frames[index]) / max(frames[index].time - frames[index - 1].time, 1e-6)
        for index in range(1, count)
    ]
    candidates: list[tuple[float, int, int, int]] = []
    hard_set = set(hard)

    for seconds in window_seconds:
        lag = max(3, int(round(seconds / interval)))
        for start in range(0, count - lag):
            if start % 500 == 0:
                check_cancelled()
            end = start + lag
            if any(index in hard_set or index in flashes for index in range(start + 1, end + 1)):
                continue
            left, right = frames[start], frames[end]
            item = _compare(left, right)
            # Gradual changes must affect color distributions or widespread structure.
            if item["score"] < 1.15:
                continue
            if item["color"] < 0.85 and not (item["spatial"] >= 0.18 and item["coverage"] >= 0.75):
                continue
            net = _distance(left, right)
            path = sum(
                _distance(frames[index - 1], frames[index])
                for index in range(start + 1, end + 1)
            )
            if path <= 1e-6 or net / path < 0.78:
                continue
            active = [
                index
                for index in range(start + 1, end + 1)
                if _distance(frames[index - 1], frames[index]) >= net * 0.06
            ]
            if len(active) < 3:
                continue
            largest = max(
                _distance(frames[index - 1], frames[index])
                for index in range(start + 1, end + 1)
            )
            if largest > net * 0.65:
                continue

            # Expand to the full transition while the same directional change continues.
            direction = right.vector - left.vector
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-6:
                continue
            direction = direction / norm
            typical = net / max(right.time - left.time, 1e-6)

            def continues(index: int) -> bool:
                if index <= 0 or index >= count or index in hard_set or index in flashes:
                    return False
                change = frames[index].vector - frames[index - 1].vector
                dt = max(frames[index].time - frames[index - 1].time, 1e-6)
                projected = float(np.dot(change, direction)) / dt
                return projected >= max(0.04, typical * 0.30)

            begin = start
            while begin < end and not continues(begin + 1):
                begin += 1
            finish = end
            while finish > begin and not continues(finish):
                finish -= 1
            while begin > 0 and frames[start].time - frames[begin - 1].time <= 2.0 and continues(begin):
                begin -= 1
            while finish + 1 < count and frames[finish + 1].time - frames[end].time <= 2.0 and continues(finish + 1):
                finish += 1
            if finish - begin < 3:
                continue

            # Continuous camera pans keep changing outside the candidate window.
            outside = []
            for index in range(max(1, begin - 3), begin + 1):
                outside.append(rates[index])
            for index in range(finish + 1, min(count, finish + 4)):
                outside.append(rates[index])
            inside = float(np.mean(rates[begin + 1 : finish + 1]))
            if outside and float(np.median(outside)) > max(0.08, inside * 0.55):
                continue
            if frames[finish].time - frames[begin].time > 3.5:
                continue

            total = _distance(frames[begin], frames[finish])
            midpoint = (begin + finish + 1) // 2
            for index in range(begin + 1, finish + 1):
                if _distance(frames[begin], frames[index]) >= total * 0.5:
                    midpoint = index
                    break
            candidates.append((item["score"] * net / path, begin, midpoint, finish))

    selected: list[tuple[int, int, int]] = []
    for _, begin, midpoint, finish in sorted(candidates, key=lambda value: -value[0]):
        if any(begin <= other_end and finish >= other_begin for other_begin, _, other_end in selected):
            continue
        selected.append((begin, midpoint, finish))
    return sorted(selected)


def _read_samples(
    video_path: Path,
    config: dict[str, Any],
    window_start: float,
    window_end: float,
    fps: float,
) -> list[_Frame]:
    try:
        return _read_timed_samples(video_path, config, window_start, window_end)[0]
    except ValueError as exc:
        logger.warning("timed decoding failed (%s), counting frames instead", exc)
    return _read_counted_samples(video_path, config, window_start, window_end, fps)


def _read_timed_samples(
    video_path: Path,
    config: dict[str, Any],
    window_start: float,
    window_end: float,
) -> tuple[list[_Frame], list[float]]:
    """Samples placed by real timestamps, plus the change between every pair of frames."""
    from auto_amv.pipeline import frame_reader

    settings = config.get("scene_detection", {})
    sample_fps = float(settings.get("sample_fps", 6))
    resize_width = int(settings.get("resize_width", 160))
    stream = frame_reader.open_stream(video_path)
    size = (resize_width, max(1, int(stream.height * resize_width / max(stream.width, 1))))
    step = max(1, int(round(stream.fps / max(sample_fps, 1.0))))
    samples: list[_Frame] = []
    changes: list[float] = []
    previous = None
    for index, frame in frame_reader.read_frames(stream, size, window_start, window_end + 0.05,
                                                 hardware=settings.get("hardware_decode")):
        small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        changes.append(0.0 if previous is None else float(np.mean(np.abs(small - previous))))
        previous = small
        if index % step == 0:
            samples.append(_features(frame, window_start + index / stream.fps))
    if not samples:
        raise frame_reader.DecodeError(f"no frames decoded: {Path(video_path).name}")
    return samples, changes


def _refine_from_changes(cuts: list[dict[str, Any]], changes: list[float], start: float,
                         fps: float) -> dict[float, float]:
    result: dict[float, float] = {}
    for cut in cuts:
        first = max(0, int(round((float(cut["begin"]) - start) * fps)))
        last = min(len(changes) - 1, int(round((float(cut["time"]) - start) * fps)))
        if last <= first:
            continue
        best = first + 1 + int(np.argmax(changes[first + 1:last + 1]))
        if changes[best] > 0.005:
            result[float(cut["time"])] = start + best / fps
    return result


def _read_counted_samples(
    video_path: Path,
    config: dict[str, Any],
    window_start: float,
    window_end: float,
    fps: float,
) -> list[_Frame]:
    settings = config.get("scene_detection", {})
    sample_fps = float(settings.get("sample_fps", 6))
    resize_width = int(settings.get("resize_width", 160))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"unable to open video: {video_path.name}")
    if window_start > 0:
        capture.set(cv2.CAP_PROP_POS_MSEC, window_start * 1000.0)
    step = max(1, int(round(fps / max(sample_fps, 1.0))))
    samples: list[_Frame] = []
    frame_index = int(round(window_start * fps))
    try:
        while True:
            timestamp = frame_index / fps
            if timestamp > window_end + 0.05:
                break
            if timestamp + 1e-3 < window_start or frame_index % step != 0:
                if not capture.grab():
                    break
                frame_index += 1
                continue
            ok, frame = capture.read()
            if not ok:
                break
            samples.append(_features(_resize(frame, resize_width), timestamp))
            frame_index += 1
            if len(samples) % 120 == 0:
                check_cancelled()
    finally:
        capture.release()
    return samples


def _cluster_transitions(
    samples: list[_Frame],
    hard: list[int],
    comparisons: list[dict[str, float]],
    flashes: set[int],
) -> tuple[list[int], list[tuple[int, int, int]]]:
    """Merge consecutive detections that belong to one short dissolve."""
    remaining: list[int] = []
    gradual: list[tuple[int, int, int]] = []
    consumed: set[int] = set()
    count = len(samples)

    def distance(index: int) -> float:
        return _distance(samples[index - 1], samples[index])

    for index in hard:
        if index in consumed:
            continue
        begin = index - 1
        finish = index
        direction = (samples[index].rgb - samples[index - 1].rgb).ravel()
        norm = float(np.linalg.norm(direction))
        peak = norm
        if norm > 1e-6:
            direction = direction / norm

            def aligned(step: int) -> bool:
                if step <= 0 or step >= count or step in flashes:
                    return False
                change = (samples[step].rgb - samples[step - 1].rgb).ravel()
                length = float(np.linalg.norm(change))
                if length < max(0.1, peak * 0.25):
                    return False
                return float(np.dot(change, direction)) / length >= 0.75

            while begin > 0 and samples[index].time - samples[begin - 1].time <= 1.5 and aligned(begin):
                begin -= 1
            while finish + 1 < count and samples[finish + 1].time - samples[index].time <= 1.5 and aligned(finish + 1):
                finish += 1

        steps = finish - begin
        total = _distance(samples[begin], samples[finish])
        largest = max((distance(step) for step in range(begin + 1, finish + 1)), default=0.0)
        if steps >= 3 and total > 1e-6 and largest < total * 0.7:
            midpoint = finish
            for step in range(begin + 1, finish + 1):
                if _distance(samples[begin], samples[step]) >= total * 0.5:
                    midpoint = step
                    break
            gradual.append((begin, midpoint, finish))
            consumed.update(range(begin + 1, finish + 1))
        else:
            remaining.append(index)
    return remaining, gradual


def _analyze_samples(
    samples: list[_Frame],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    settings = config.get("scene_detection", {})
    threshold = float(settings.get("threshold", 0.35))
    sensitivity = float(settings.get("color_sensitivity", 1.0))
    hard, comparisons, flashes = _hard_cuts(samples, threshold, max(0.1, sensitivity))
    clustered: list[tuple[int, int, int]] = []
    if bool(settings.get("detect_gradual", True)):
        hard, clustered = _cluster_transitions(samples, hard, comparisons, flashes)
    transitions: list[dict[str, Any]] = [
        {
            "time": samples[midpoint].time,
            "begin": samples[begin].time,
            "end": samples[finish].time,
            "gradual": True,
        }
        for begin, midpoint, finish in clustered
    ]
    transitions.extend([
        {
            "time": samples[index].time,
            "begin": samples[max(0, index - 1)].time,
            "end": samples[index].time,
            "gradual": False,
        }
        for index in hard
    ])
    if bool(settings.get("detect_gradual", True)):
        blocked = list(hard)
        for begin, _, finish in clustered:
            blocked.extend(range(begin + 1, finish + 1))
        for begin, midpoint, finish in _gradual_cuts(samples, blocked, comparisons, flashes):
            transitions.append(
                {
                    "time": samples[midpoint].time,
                    "begin": samples[begin].time,
                    "end": samples[finish].time,
                    "gradual": True,
                }
            )
    transitions.sort(key=lambda item: item["time"])
    return transitions


def _histogram_scenes(
    video_path: Path,
    config: dict[str, Any],
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> list[dict[str, Any]]:
    settings = config.get("scene_detection", {})
    sample_fps = float(settings.get("sample_fps", 6))
    resize_width = int(settings.get("resize_width", 160))
    window_start, window_end, fps = analysis_window(video_path, start_time, end_time)

    changes: Optional[list[float]] = None
    try:
        samples, changes = _read_timed_samples(video_path, config, window_start, window_end)
    except ValueError as exc:
        logger.warning("timed decoding failed (%s), counting frames instead", exc)
        samples = _read_counted_samples(video_path, config, window_start, window_end, fps)
    if not samples:
        return trim_scene_tails([_scene(0, window_start, window_end, "histogram")], config)

    transitions = _analyze_samples(samples, config)
    hard = [item for item in transitions if not item["gradual"]]
    if changes is not None:
        from auto_amv.pipeline import frame_reader

        refined = _refine_from_changes(hard, changes, window_start, frame_reader.open_stream(video_path).fps)
    else:
        refined = _refine_color_cuts(video_path, hard, fps, sample_fps, resize_width)
    for item in transitions:
        if not item["gradual"] and item["time"] in refined:
            item["time"] = refined[item["time"]]
    return scenes_from_transitions(transitions, window_start, window_end, config, "histogram")


def scenes_from_transitions(
    transitions: list[dict[str, Any]],
    window_start: float,
    window_end: float,
    config: dict[str, Any],
    method: str,
) -> list[dict[str, Any]]:
    """Apply the minimum length, tail trimming and dissolve handling shared by all detectors."""
    settings = config.get("scene_detection", {})
    min_scene_length = float(settings.get("min_scene_length", 1.2))
    accepted: list[dict[str, Any]] = []
    scene_start = window_start
    for item in transitions:
        timestamp = float(item["time"])
        if timestamp <= scene_start or timestamp >= window_end:
            continue
        previous = float(accepted[-1]["time"]) if accepted else scene_start
        if timestamp - previous < min_scene_length:
            if not accepted:
                # Discard a very short opening shot instead of merging it into the next one.
                scene_start = float(item["end"]) if item["gradual"] else timestamp
                continue
            # Keep the boundary: merging would put two different shots into one scene.
            # The short preceding shot is removed below if it cannot be used.
        accepted.append(item)

    tail_trim = max(0.0, float(settings.get("tail_trim_sec", 0.5)))
    scenes: list[dict[str, Any]] = []
    boundaries: list[Optional[dict[str, Any]]] = [*accepted, None]
    for position, boundary in enumerate(boundaries):
        start = scene_start
        detected_end = float(boundary["time"]) if boundary is not None else window_end
        if boundary is not None and boundary["gradual"]:
            usable_end = min(detected_end, float(boundary["begin"]))
        else:
            usable_end = detected_end
        if tail_trim > 0:
            minimum = min(0.4, max(0.0, detected_end - start))
            end = max(start + minimum, detected_end - tail_trim)
            if boundary is not None and boundary["gradual"]:
                end = min(end, usable_end)
            scene = _scene(len(scenes), start, end, method)
            scene["detected_end_time"] = round(detected_end, 3)
        else:
            scene = _scene(len(scenes), start, usable_end, method)
        if boundary is not None and boundary["gradual"]:
            scene["transition_end"] = round(float(boundary["end"]), 3)

        short = detected_end - start < min_scene_length - 1e-6
        # Omit unusably short shots without joining them to an adjacent shot.
        if not (short and accepted and scene["duration"] < 0.6):
            scenes.append(scene)
        if boundary is not None:
            scene_start = float(boundary["end"]) if boundary["gradual"] else detected_end

    if not scenes:
        return trim_scene_tails([_scene(0, window_start, window_end, method)], config)
    for index, scene in enumerate(scenes):
        scene["id"] = index
    return scenes


def _refine_color_cuts(
    video_path: Path,
    cuts: list[dict[str, Any]],
    fps: float,
    sample_fps: float,
    resize_width: int,
) -> dict[float, float]:
    if not cuts or fps <= 1:
        return {}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {}
    result: dict[float, float] = {}
    try:
        for cut in cuts:
            check_cancelled()
            timestamp = float(cut["time"])
            start_time = max(0.0, float(cut["begin"]))
            start_frame = max(0, int(round(start_time * fps)))
            end_frame = max(start_frame + 1, int(round(timestamp * fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frames: list[tuple[int, np.ndarray]] = []
            for frame_index in range(start_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                resized = _resize(frame, resize_width)
                small = cv2.resize(resized, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                frames.append((frame_index, small))
            if len(frames) < 2:
                continue
            differences = [
                float(np.mean(np.abs(right[1] - left[1])))
                for left, right in zip(frames, frames[1:])
            ]
            best = int(np.argmax(differences))
            if differences[best] > 0.005:
                result[timestamp] = frames[best + 1][0] / fps
    finally:
        capture.release()
    return result


def refine_cut_times(
    video_path: Path,
    cut_times: list[float],
    fps: float,
    sample_fps: float,
    threshold: float,
    resize_width: int,
    min_scene_length: float,
) -> list[float]:
    if len(cut_times) < 2 or fps <= 1:
        return cut_times
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return cut_times
    span = max(1.0 / max(sample_fps, 1.0), 1.0 / fps) + (2.0 / fps)
    refined = [float(cut_times[0])]
    try:
        for cut in cut_times[1:]:
            check_cancelled()
            search_start = max(refined[-1] + min_scene_length * 0.5, float(cut) - span)
            found = _first_change_time(
                capture,
                fps,
                search_start,
                float(cut),
                threshold,
                resize_width,
            )
            refined.append(found if found is not None else float(cut))
    finally:
        capture.release()
    return refined


def refine_scene_bounds(
    video_path: Path,
    scenes: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if not scenes:
        return scenes
    settings = config.get("scene_detection", {})
    info = probe_media(video_path)
    fps = float(info.get("fps") or 24.0)
    cuts = [float(scenes[0]["start_time"])]
    cuts.extend(float(scene["end_time"]) for scene in scenes)
    refined = refine_cut_times(
        video_path,
        cuts,
        fps=fps,
        sample_fps=float(settings.get("sample_fps", 6)),
        threshold=float(settings.get("threshold", 0.35)),
        resize_width=int(settings.get("resize_width", 160)),
        min_scene_length=float(settings.get("min_scene_length", 1.2)),
    )
    updated = []
    for index, scene in enumerate(scenes):
        item = dict(scene)
        start = refined[index]
        end = refined[index + 1]
        item["start_time"] = round(start, 3)
        item["end_time"] = round(end, 3)
        item["duration"] = round(max(0.0, end - start), 3)
        updated.append(item)
    return updated


def _first_change_time(
    capture: cv2.VideoCapture,
    fps: float,
    start_time: float,
    end_time: float,
    threshold: float,
    resize_width: int,
) -> Optional[float]:
    start_frame = max(0, int(round(start_time * fps)))
    end_frame = max(start_frame + 1, int(round(end_time * fps)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    anchor_hist = None
    anchor_gray = None
    frame_index = start_frame
    while frame_index <= end_frame:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        resized = _resize(frame, resize_width)
        hist = _histogram(resized)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        if anchor_hist is None or anchor_gray is None:
            anchor_hist = hist
            anchor_gray = gray
            frame_index += 1
            continue
        hist_distance = float(cv2.compareHist(anchor_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        frame_delta = float(np.mean(cv2.absdiff(anchor_gray, gray))) / 255.0
        if hist_distance >= threshold or frame_delta >= 0.18:
            return frame_index / fps
        frame_index += 1
    return None


def trim_scene_tails(scenes: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Move automatic scene endings earlier to avoid remnants of the next shot."""
    settings = config.get("scene_detection") or {}
    trim = max(0.0, float(settings.get("tail_trim_sec", 0.5)))
    result = []
    for scene in scenes:
        item = dict(scene)
        if "detected_end_time" in item or trim <= 0:
            result.append(item)
            continue
        start = float(item["start_time"])
        end = float(item["end_time"])
        minimum = min(0.4, max(0.0, end - start))
        new_end = max(start + minimum, end - trim)
        item["detected_end_time"] = round(end, 3)
        item["end_time"] = round(new_end, 3)
        item["duration"] = round(max(0.0, new_end - start), 3)
        result.append(item)
    return result


def _scene(index: int, start: float, end: float, method: str) -> dict[str, Any]:
    return {
        "id": index,
        "start_time": round(start, 3),
        "end_time": round(end, 3),
        "duration": round(end - start, 3),
        "scene_method": method,
        "detection_version": SCENE_DETECTION_VERSION,
    }
