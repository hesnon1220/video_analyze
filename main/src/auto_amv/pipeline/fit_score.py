from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import librosa
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.timeline_qa import _flash_islands
from auto_amv.pipeline.vectors import cosine_similarity


def score_edit(
    plan: dict[str, Any],
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    audio_path: Optional[Path] = None,
    config: Optional[dict[str, Any]] = None,
    spectrum: Optional[dict[str, Any]] = None,
    semantic_index: Optional[Any] = None,
) -> dict[str, Any]:
    settings = (config or {}).get("refine") or {}
    qa = (config or {}).get("timeline_qa") or {}
    weights = settings.get("weights") or {}
    rhythm_w = float(weights.get("rhythm", 0.35))
    continuity_w = float(weights.get("continuity", 0.25))
    color_w = float(weights.get("color", 0.25))
    spectrum_w = float(weights.get("spectrum", 0.15))
    tolerance = float(qa.get("beat_tolerance_sec", settings.get("beat_tolerance_sec", 0.08)))
    flash_max = int(qa.get("flash_max_frames", 4))
    sample_width = int(qa.get("sample_width", 160))

    clips = list(plan.get("clips") or [])
    duration = float(plan.get("audio_duration") or rhythm.get("duration") or 0.0)
    beats = [float(item) for item in rhythm.get("beat_times") or [] if 0 <= float(item) <= duration + 0.05]
    onsets = [float(item) for item in rhythm.get("onset_times") or [] if 0 <= float(item) <= duration + 0.05]
    anchors = sorted(set(round(item, 3) for item in beats + onsets))
    interval = _beat_interval(rhythm, beats)

    rhythm_score, rhythm_issues = _rhythm_score(clips, anchors, interval, tolerance)
    if semantic_index is None:
        semantic_index = load_semantic_index(config, videos)
    blend = semantic_blend(config) if semantic_index is not None else 0.0
    if blend > 0:
        continuity_score, continuity_issues = _continuity_score(clips, semantic_index, blend)
    else:
        continuity_score, continuity_issues = _continuity_score(clips)
    frames = _sample_plan_frames(plan, videos, sample_width)
    islands = _flash_islands(frames, flash_max) if frames["times"] else []
    color_score, color_issues = _color_score(clips, frames, islands, tolerance)
    spectrum = spectrum or _load_spectrum(audio_path)
    spectrum_score, spectrum_issues = _spectrum_score(clips, spectrum, onsets, tolerance)

    parts = [
        (rhythm_w, rhythm_score),
        (continuity_w, continuity_score),
        (color_w, color_score if frames["times"] else None),
        (spectrum_w, spectrum_score if spectrum else None),
    ]
    usable = [(weight, value) for weight, value in parts if value is not None]
    total_weight = sum(weight for weight, _ in usable) or 1.0
    total = sum(weight * float(value) for weight, value in usable) / total_weight
    issues = rhythm_issues + continuity_issues + color_issues + spectrum_issues
    return {
        "total": round(float(total), 4),
        "rhythm": round(float(rhythm_score), 4),
        "continuity": round(float(continuity_score), 4),
        "color": None if not frames["times"] else round(float(color_score), 4),
        "spectrum": None if not spectrum else round(float(spectrum_score), 4),
        "flash_count": len(islands),
        "flash_islands": islands,
        "issue_count": len(issues),
        "issues": issues,
        "sampled_frames": len(frames["times"]),
    }


def public_fit_score(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "total": payload.get("total"),
        "rhythm": payload.get("rhythm"),
        "continuity": payload.get("continuity"),
        "color": payload.get("color"),
        "spectrum": payload.get("spectrum"),
        "flash_count": payload.get("flash_count"),
        "flash_islands": payload.get("flash_islands") or [],
        "issue_count": payload.get("issue_count"),
        "issues": payload.get("issues") or [],
        "rounds": payload.get("rounds"),
        "converged": payload.get("converged"),
        "history": payload.get("history") or [],
    }


def load_spectrum(audio_path: Optional[Path]) -> Optional[dict[str, Any]]:
    return _load_spectrum(audio_path)


def _rhythm_score(
    clips: list[dict[str, Any]],
    anchors: list[float],
    interval: float,
    tolerance: float,
) -> tuple[float, list[dict[str, Any]]]:
    if not clips:
        return 0.0, [{"kind": "empty_plan"}]
    issues = []
    cut_hits = 0
    cuts = [float(clip["timeline_start"]) for clip in clips[1:]]
    for stamp in cuts:
        nearest = min(anchors, key=lambda item: abs(item - stamp)) if anchors else None
        offset = None if nearest is None else abs(nearest - stamp)
        if offset is not None and offset <= tolerance:
            cut_hits += 1
        else:
            issues.append({"kind": "offbeat_cut", "time": round(stamp, 3), "offset": None if offset is None else round(offset, 3)})
    cut_score = 1.0 if not cuts else cut_hits / len(cuts)

    length_scores = []
    for clip in clips:
        span = float(clip["timeline_end"]) - float(clip["timeline_start"])
        if interval <= 0:
            length_scores.append(1.0)
            continue
        beats = span / interval
        nearest = max(1, round(beats))
        error = abs(beats - nearest)
        length_scores.append(max(0.0, 1.0 - error))
        if error > 0.35:
            issues.append(
                {
                    "kind": "offbeat_length",
                    "index": clip.get("index"),
                    "time": clip.get("timeline_start"),
                    "beats": round(beats, 3),
                }
            )
    length_score = sum(length_scores) / len(length_scores)
    return 0.7 * cut_score + 0.3 * length_score, issues


def load_semantic_index(config: Optional[dict[str, Any]], videos: list[dict[str, Any]]) -> Optional[Any]:
    from auto_amv.pipeline.planner import _semantic_index

    return _semantic_index(config, videos)


def semantic_blend(config: Optional[dict[str, Any]]) -> float:
    from auto_amv.pipeline.planner import _setting

    return max(0.0, min(1.0, _setting(config, "semantic_blend", 0.4)))


def blend_similarity(
    similarity: Optional[float],
    index: Optional[Any],
    left: dict[str, Any],
    right: dict[str, Any],
    weight: float,
) -> Optional[float]:
    """Mix semantic similarity into the basic one. Pairs without vectors keep the basic value."""
    if index is None or weight <= 0:
        return similarity
    raw = index.similarity(
        index.row(left.get("video_id"), left.get("scene_id")),
        index.row(right.get("video_id"), right.get("scene_id")),
    )
    if raw is None:
        return similarity
    # Map onto the range of the basic vectors: an average pair of this job scores 0.7,
    # and a pair one deviation below average reaches the weak-continuity limit.
    z = max(-2.0, min(2.0, (raw - index.mean) / index.std))
    semantic = 0.7 + 0.15 * z
    if similarity is None:
        return semantic
    return (1.0 - weight) * similarity + weight * semantic


def _continuity_score(
    clips: list[dict[str, Any]],
    semantic_index: Optional[Any] = None,
    blend: float = 0.0,
) -> tuple[float, list[dict[str, Any]]]:
    if len(clips) < 2:
        return 1.0, []
    values = []
    issues = []
    for previous, current in zip(clips, clips[1:]):
        similarity = cosine_similarity(previous.get("vector"), current.get("vector"))
        if semantic_index is not None:
            similarity = blend_similarity(similarity, semantic_index, previous, current, blend)
        if similarity is None:
            values.append(0.5)
            continue
        same_section = str(previous.get("section") or "") and str(previous.get("section") or "") == str(current.get("section") or "")
        if same_section:
            values.append(max(0.0, min(1.0, similarity)))
            if similarity < 0.55:
                issues.append(
                    {
                        "kind": "weak_continuity",
                        "index": current.get("index"),
                        "time": current.get("timeline_start"),
                        "similarity": round(similarity, 4),
                    }
                )
        else:
            values.append(max(0.0, min(1.0, 0.45 + 0.55 * (1.0 - similarity))))
    return sum(values) / len(values), issues


def _color_score(
    clips: list[dict[str, Any]],
    frames: dict[str, Any],
    islands: list[dict[str, Any]],
    tolerance: float,
) -> tuple[float, list[dict[str, Any]]]:
    if not frames["times"]:
        return 0.5, [{"kind": "color_unavailable"}]
    issues = []
    flash_penalty = min(1.0, 0.18 * len(islands))
    for island in islands:
        issues.append(
            {
                "kind": "flash_island",
                "time": island.get("start"),
                "frames": island.get("frames"),
                "index": _clip_index_at(clips, float(island.get("start") or 0.0)),
            }
        )
    deltas = frames["delta"]
    times = frames["times"]
    threshold = _curve_threshold(deltas)
    missed = 0
    cuts = [float(clip["timeline_start"]) for clip in clips[1:]]
    for stamp in cuts:
        window = [deltas[index] for index, time in enumerate(times) if abs(time - stamp) <= max(tolerance, 0.12)]
        if not window or max(window) < threshold:
            missed += 1
            issues.append({"kind": "weak_color_cut", "time": round(stamp, 3)})
    missed_penalty = 0.0 if not cuts else 0.45 * (missed / len(cuts))

    internal = 0
    for clip in clips:
        start = float(clip["timeline_start"])
        end = float(clip["timeline_end"])
        inner = [
            deltas[index]
            for index, time in enumerate(times)
            if start + 0.12 < time < end - 0.12
        ]
        spikes = sum(1 for value in inner if value >= threshold)
        if spikes >= 3:
            internal += 1
            issues.append({"kind": "internal_spike", "index": clip.get("index"), "time": start, "spikes": spikes})
    internal_penalty = min(0.4, 0.08 * internal)
    score = max(0.0, 1.0 - flash_penalty - missed_penalty - internal_penalty)
    return score, issues


def _spectrum_score(
    clips: list[dict[str, Any]],
    spectrum: Optional[dict[str, Any]],
    onsets: list[float],
    tolerance: float,
) -> tuple[float, list[dict[str, Any]]]:
    peaks = list(onsets)
    if spectrum:
        peaks = sorted(set(peaks + [float(item) for item in spectrum.get("onset_peaks") or []]))
    cuts = [float(clip["timeline_start"]) for clip in clips[1:]]
    if not cuts:
        return 1.0, []
    if not peaks:
        return 0.5, [{"kind": "spectrum_unavailable"}]
    issues = []
    hits = 0
    window = max(tolerance, 0.12)
    for stamp in cuts:
        nearest = min(peaks, key=lambda item: abs(item - stamp))
        if abs(nearest - stamp) <= window:
            hits += 1
        else:
            issues.append({"kind": "cut_off_onset", "time": round(stamp, 3), "nearest_onset": round(nearest, 3)})
    return hits / len(cuts), issues


def _sample_plan_frames(plan: dict[str, Any], videos: list[dict[str, Any]], sample_width: int) -> dict[str, Any]:
    paths = {str(video.get("id")): str(video.get("path") or "") for video in videos}
    fps = _plan_fps(plan, videos)
    times: list[float] = []
    means: list[list[float]] = []
    hists: list[np.ndarray] = []
    delta: list[float] = []
    previous = None
    captures: dict[str, cv2.VideoCapture] = {}
    try:
        for clip in plan.get("clips") or []:
            check_cancelled()
            path = str(clip.get("video_path") or paths.get(str(clip.get("video_id"))) or "")
            if not path or not Path(path).exists():
                return {"times": [], "means": [], "hists": [], "delta": [], "fps": fps, "duration": 0.0}
            capture = captures.get(path)
            if capture is None:
                capture = cv2.VideoCapture(path)
                if not capture.isOpened():
                    return {"times": [], "means": [], "hists": [], "delta": [], "fps": fps, "duration": 0.0}
                captures[path] = capture
            source_fps = float(capture.get(cv2.CAP_PROP_FPS) or fps) or fps
            source_start = float(clip.get("source_start") or 0.0)
            source_duration = float(clip.get("source_duration") or 0.0)
            timeline_start = float(clip.get("timeline_start") or 0.0)
            frame_count = max(1, int(round(source_duration * fps)))
            start_frame = max(0, int(round(source_start * source_fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for index in range(frame_count):
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                scale = sample_width / max(width, 1)
                small = cv2.resize(frame, (sample_width, max(1, int(round(height * scale)))))
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                mean = small.mean(axis=(0, 1))
                stamp = timeline_start + index / fps
                times.append(stamp)
                means.append([float(mean[2]), float(mean[1]), float(mean[0])])
                hists.append(hist)
                if previous is None:
                    delta.append(0.0)
                else:
                    delta.append(float(1.0 - cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)))
                previous = hist
    finally:
        for capture in captures.values():
            capture.release()
    duration = times[-1] + (1.0 / fps) if times else 0.0
    return {"fps": fps, "duration": duration, "times": times, "means": means, "hists": hists, "delta": delta}


def _load_spectrum(audio_path: Optional[Path]) -> Optional[dict[str, Any]]:
    if audio_path is None or not Path(audio_path).exists():
        return None
    waveform, sample_rate = librosa.load(str(audio_path), sr=22050, mono=True)
    hop = 512
    onset = librosa.onset.onset_strength(y=waveform, sr=sample_rate, hop_length=hop)
    peaks = librosa.onset.onset_detect(onset_envelope=onset, sr=sample_rate, hop_length=hop, units="time")
    return {
        "duration": float(len(waveform) / sample_rate) if sample_rate else 0.0,
        "onset_peaks": [round(float(item), 3) for item in peaks],
    }


def _plan_fps(plan: dict[str, Any], videos: list[dict[str, Any]]) -> float:
    for video in videos:
        fps = float((video.get("info") or {}).get("fps") or 0.0)
        if fps > 1:
            return fps
    return float(plan.get("fps") or 24.0)


def _beat_interval(rhythm: dict[str, Any], beats: list[float]) -> float:
    if len(beats) >= 2:
        gaps = [right - left for left, right in zip(beats, beats[1:]) if right > left]
        if gaps:
            return float(np.median(np.asarray(gaps, dtype=np.float32)))
    bpm = float(rhythm.get("bpm") or 0.0)
    return 60.0 / bpm if bpm > 1 else 0.5


def _curve_threshold(deltas: list[float]) -> float:
    values = np.array(deltas[1:] or [0.0], dtype=np.float32)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) or 0.02
    return max(0.28, median + 4.0 * mad)


def _clip_index_at(clips: list[dict[str, Any]], stamp: float) -> Optional[int]:
    for clip in clips:
        if float(clip["timeline_start"]) - 0.02 <= stamp <= float(clip["timeline_end"]) + 0.02:
            return int(clip.get("index") or 0)
    return None
