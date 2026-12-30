from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import librosa
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.probe import probe_media, run_command


def _write_image(path: Path, canvas: np.ndarray) -> None:
    # cv2.imwrite cannot handle non-ASCII paths on Windows.
    ok, encoded = cv2.imencode(Path(path).suffix or ".png", canvas)
    if ok:
        Path(path).write_bytes(encoded.tobytes())


def inspect_timeline(
    video_path: Path,
    output_dir: Path,
    audio_path: Optional[Path] = None,
    plan: Optional[dict[str, Any]] = None,
    rhythm: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    settings = (config or {}).get("timeline_qa") or {}
    flash_max = int(settings.get("flash_max_frames", 4))
    beat_tolerance = float(settings.get("beat_tolerance_sec", 0.08))
    sample_width = int(settings.get("sample_width", 160))
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = _sample_color_frames(video_path, sample_width)
    if len(frames["times"]) < 2:
        raise ValueError("成片影格不足，無法檢查色彩曲線")

    islands = _flash_islands(frames, flash_max)
    detected_cuts = _detected_cuts(frames, islands)
    spectrum = _spectrum(video_path, audio_path, output_dir)
    song_duration = float((rhythm or {}).get("duration") or spectrum["duration"] or frames["duration"])
    beats = [float(item) for item in (rhythm or {}).get("beat_times") or [] if 0 <= float(item) <= song_duration]
    onsets = [float(item) for item in (rhythm or {}).get("onset_times") or [] if 0 <= float(item) <= song_duration]
    anchors = sorted(set(round(item, 3) for item in beats + onsets))
    planned_cuts = _planned_cuts(plan, song_duration)

    planned_report = [_align_event(item, anchors, beat_tolerance, "planned") for item in planned_cuts]
    detected_report = [_align_event(item, anchors, beat_tolerance, "detected") for item in detected_cuts]
    onset_report = _onset_coverage(spectrum["onset_peaks"], detected_cuts, planned_cuts, beat_tolerance, song_duration)
    missed_cuts = _missed_visual_cuts(planned_cuts, detected_cuts, beat_tolerance)

    compare_path = output_dir / "color_spectrum_compare.png"
    color_path = output_dir / "color_curve.png"
    spectrum_path = output_dir / "spectrogram.png"
    _draw_color_chart(color_path, frames, islands, planned_cuts, beats)
    _draw_spectrum_chart(spectrum_path, spectrum, beats, planned_cuts)
    _draw_compare_chart(compare_path, frames, spectrum, islands, planned_cuts, beats)

    payload = {
        "duration": round(float(frames["duration"]), 3),
        "fps": round(float(frames["fps"]), 5),
        "frame_count": len(frames["times"]),
        "song_duration": round(song_duration, 3),
        "flash_count": len(islands),
        "offbeat_planned": sum(1 for item in planned_report if not item["on_beat"]),
        "offbeat_detected": sum(1 for item in detected_report if not item["on_beat"]),
        "missed_cuts": len(missed_cuts),
        "missed_onsets": sum(1 for item in onset_report if item["status"] == "missed"),
        "flash_islands": islands,
        "planned_cuts": planned_report,
        "detected_cuts": detected_report,
        "missed_visual_cuts": missed_cuts,
        "onset_checks": onset_report,
        "color_curve": _downsample_pairs(frames["times"], frames["delta"]),
        "onset_curve": _downsample_pairs(spectrum["onset_times"], spectrum["onset_values"]),
        "charts": {
            "color_curve": color_path.name,
            "spectrogram": spectrum_path.name,
            "compare": compare_path.name,
        },
    }
    (output_dir / "timeline_qa.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def public_timeline_qa(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "duration": payload.get("duration"),
        "fps": payload.get("fps"),
        "frame_count": payload.get("frame_count"),
        "song_duration": payload.get("song_duration"),
        "flash_count": payload.get("flash_count"),
        "offbeat_planned": payload.get("offbeat_planned"),
        "offbeat_detected": payload.get("offbeat_detected"),
        "missed_cuts": payload.get("missed_cuts"),
        "missed_onsets": payload.get("missed_onsets"),
        "flash_islands": payload.get("flash_islands") or [],
        "planned_cuts": payload.get("planned_cuts") or [],
        "detected_cuts": payload.get("detected_cuts") or [],
        "onset_checks": payload.get("onset_checks") or [],
        "charts": payload.get("charts") or {},
    }


def _sample_color_frames(video_path: Path, sample_width: int) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("無法讀取成片")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or float(probe_media(video_path).get("fps") or 24.0)
    times: list[float] = []
    means: list[list[float]] = []
    hists: list[np.ndarray] = []
    delta: list[float] = [0.0]
    index = 0
    previous = None
    try:
        while True:
            if index % 60 == 0:
                check_cancelled()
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
            times.append(index / fps)
            means.append([float(mean[2]), float(mean[1]), float(mean[0])])
            hists.append(hist)
            if previous is not None:
                delta.append(float(1.0 - cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)))
            previous = hist
            index += 1
    finally:
        capture.release()
    duration = times[-1] + (1.0 / fps) if times else 0.0
    return {
        "fps": fps,
        "duration": duration,
        "times": times,
        "means": means,
        "hists": hists,
        "delta": delta,
    }


def _flash_islands(frames: dict[str, Any], flash_max: int) -> list[dict[str, Any]]:
    times = frames["times"]
    hists = frames["hists"]
    means = frames["means"]
    deltas = frames["delta"]
    if len(times) < 4:
        return []
    threshold = _cut_threshold(deltas)
    runs = _stable_runs(deltas, threshold)
    islands = []
    for index, (start, end) in enumerate(runs):
        length = end - start + 1
        if length < 1 or length > flash_max:
            continue
        if index == 0 or index == len(runs) - 1:
            continue
        prev_start, prev_end = runs[index - 1]
        next_start, next_end = runs[index + 1]
        if (prev_end - prev_start + 1) < 6 or (next_end - next_start + 1) < 6:
            continue
        island_hist = _mean_hist(hists[start : end + 1])
        prev_hist = hists[prev_end]
        next_hist = hists[next_start]
        to_prev = float(1.0 - cv2.compareHist(island_hist, prev_hist, cv2.HISTCMP_CORREL))
        to_next = float(1.0 - cv2.compareHist(island_hist, next_hist, cv2.HISTCMP_CORREL))
        neighbor = float(1.0 - cv2.compareHist(prev_hist, next_hist, cv2.HISTCMP_CORREL))
        island_luma = float(np.mean(means[start : end + 1]))
        prev_luma = float(np.mean(means[prev_end]))
        if to_prev < threshold or to_next < threshold:
            continue
        kind = "return_flash" if neighbor < threshold else "bridge_flash"
        if island_luma >= 220 and island_luma - prev_luma >= 40:
            kind = "white_flash"
        islands.append(
            {
                "start": round(times[start], 3),
                "end": round(times[end] + (times[1] - times[0]), 3),
                "frames": length,
                "kind": kind,
                "delta_prev": round(to_prev, 4),
                "delta_next": round(to_next, 4),
            }
        )
    return islands


def _detected_cuts(frames: dict[str, Any], islands: list[dict[str, Any]]) -> list[float]:
    times = frames["times"]
    deltas = frames["delta"]
    threshold = _cut_threshold(deltas)
    blocked = []
    for island in islands:
        blocked.append((float(island["start"]) - 0.02, float(island["end"]) + 0.02))
    cuts = []
    for index, value in enumerate(deltas):
        if index == 0 or value < threshold:
            continue
        stamp = times[index]
        if any(start <= stamp <= end for start, end in blocked):
            continue
        if cuts and stamp - cuts[-1] < 0.12:
            continue
        cuts.append(round(stamp, 3))
    return cuts


def _stable_runs(deltas: list[float], threshold: float) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(deltas)):
        if deltas[index] >= threshold:
            runs.append((start, index - 1))
            start = index
    runs.append((start, len(deltas) - 1))
    return runs


def _cut_threshold(deltas: list[float]) -> float:
    values = np.array(deltas[1:] or [0.0], dtype=np.float32)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) or 0.02
    return max(0.28, median + 4.0 * mad)


def _mean_hist(hists: list[np.ndarray]) -> np.ndarray:
    stacked = np.mean(np.stack(hists, axis=0), axis=0).astype(np.float32)
    total = float(stacked.sum()) or 1.0
    return stacked / total


def _spectrum(video_path: Path, audio_path: Optional[Path], output_dir: Path) -> dict[str, Any]:
    source = audio_path if audio_path and audio_path.exists() else None
    extracted = output_dir / "qa_audio.wav"
    if source is None:
        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "22050",
                str(extracted),
            ],
            timeout=180,
        )
        source = extracted
    waveform, sample_rate = librosa.load(str(source), sr=22050, mono=True)
    hop = 512
    mel = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, hop_length=hop, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    onset = librosa.onset.onset_strength(y=waveform, sr=sample_rate, hop_length=hop)
    onset_times = librosa.frames_to_time(np.arange(len(onset)), sr=sample_rate, hop_length=hop)
    peaks = librosa.onset.onset_detect(onset_envelope=onset, sr=sample_rate, hop_length=hop, units="time")
    duration = float(len(waveform) / sample_rate) if sample_rate else 0.0
    return {
        "duration": duration,
        "mel_db": mel_db,
        "times": librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sample_rate, hop_length=hop),
        "onset_times": [float(item) for item in onset_times],
        "onset_values": [float(item) for item in onset],
        "onset_peaks": [round(float(item), 3) for item in peaks],
    }


def _planned_cuts(plan: Optional[dict[str, Any]], song_duration: float) -> list[float]:
    cuts = []
    for clip in (plan or {}).get("clips") or []:
        start = float(clip.get("timeline_start") or 0.0)
        if start <= 0.02 or start > song_duration + 0.05:
            continue
        cuts.append(round(start, 3))
    return cuts


def _align_event(stamp: float, anchors: list[float], tolerance: float, source: str) -> dict[str, Any]:
    if not anchors:
        return {"time": stamp, "source": source, "nearest_beat": None, "offset": None, "on_beat": False, "status": "unchecked"}
    nearest = min(anchors, key=lambda item: abs(item - stamp))
    offset = round(stamp - nearest, 3)
    on_beat = abs(offset) <= tolerance
    return {
        "time": stamp,
        "source": source,
        "nearest_beat": nearest,
        "offset": offset,
        "on_beat": on_beat,
        "status": "on_beat" if on_beat else "offbeat",
    }


def _missed_visual_cuts(planned_cuts: list[float], detected_cuts: list[float], tolerance: float) -> list[dict[str, Any]]:
    missed = []
    window = max(tolerance, 0.12)
    for stamp in planned_cuts:
        nearest = min(detected_cuts, key=lambda item: abs(item - stamp)) if detected_cuts else None
        if nearest is None or abs(nearest - stamp) > window:
            missed.append(
                {
                    "time": stamp,
                    "nearest_detected": nearest,
                    "offset": None if nearest is None else round(nearest - stamp, 3),
                }
            )
    return missed


def _onset_coverage(
    peaks: list[float],
    detected_cuts: list[float],
    planned_cuts: list[float],
    tolerance: float,
    song_duration: float,
) -> list[dict[str, Any]]:
    cuts = sorted(set(detected_cuts + planned_cuts))
    checks = []
    for peak in peaks:
        if peak > song_duration:
            continue
        nearest = min(cuts, key=lambda item: abs(item - peak)) if cuts else None
        offset = None if nearest is None else round(nearest - peak, 3)
        hit = nearest is not None and abs(nearest - peak) <= max(tolerance, 0.12)
        checks.append(
            {
                "time": peak,
                "nearest_cut": nearest,
                "offset": offset,
                "status": "hit" if hit else "missed",
            }
        )
    return checks


def _downsample_pairs(times: list[float], values: list[float], limit: int = 480) -> list[dict[str, float]]:
    if not times:
        return []
    if len(times) <= limit:
        return [{"time": round(float(time), 3), "value": round(float(value), 4)} for time, value in zip(times, values)]
    step = max(1, len(times) // limit)
    return [
        {"time": round(float(times[index]), 3), "value": round(float(values[index]), 4)}
        for index in range(0, len(times), step)
    ]


def _draw_color_chart(
    path: Path,
    frames: dict[str, Any],
    islands: list[dict[str, Any]],
    cuts: list[float],
    beats: list[float],
) -> None:
    width, height = 1200, 220
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    _paint_ribbon(canvas, 16, 64, frames)
    _paint_curve(canvas, 80, 200, frames["times"], frames["delta"], (80, 210, 190))
    _paint_markers(canvas, frames["duration"], cuts, (80, 180, 255), 8, 210)
    _paint_markers(canvas, frames["duration"], [item["start"] for item in islands], (80, 80, 255), 8, 210)
    _paint_markers(canvas, frames["duration"], beats, (70, 70, 90), 200, 210)
    _write_image(path, canvas)


def _draw_spectrum_chart(
    path: Path,
    spectrum: dict[str, Any],
    beats: list[float],
    cuts: list[float],
) -> None:
    width, height = 1200, 240
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    _paint_spectrogram(canvas, 16, 210, spectrum)
    duration = float(spectrum["duration"] or 1.0)
    _paint_markers(canvas, duration, cuts, (80, 180, 255), 8, 220)
    _paint_markers(canvas, duration, beats, (90, 210, 160), 210, 228)
    _write_image(path, canvas)


def _draw_compare_chart(
    path: Path,
    frames: dict[str, Any],
    spectrum: dict[str, Any],
    islands: list[dict[str, Any]],
    cuts: list[float],
    beats: list[float],
) -> None:
    width, height = 1200, 420
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    _paint_ribbon(canvas, 12, 52, frames)
    _paint_curve(canvas, 64, 170, frames["times"], frames["delta"], (80, 210, 190))
    _paint_spectrogram(canvas, 186, 390, spectrum)
    duration = max(float(frames["duration"]), float(spectrum["duration"] or 0.0), 0.1)
    _paint_markers(canvas, duration, cuts, (80, 180, 255), 8, 400)
    _paint_markers(canvas, duration, [item["start"] for item in islands], (70, 70, 255), 8, 400)
    _paint_markers(canvas, duration, beats, (90, 210, 160), 392, 408)
    _write_image(path, canvas)


def _paint_ribbon(canvas: np.ndarray, top: int, bottom: int, frames: dict[str, Any]) -> None:
    width = canvas.shape[1]
    means = frames["means"]
    if not means:
        return
    for x in range(width):
        index = min(len(means) - 1, int(x * len(means) / width))
        red, green, blue = means[index]
        canvas[top:bottom, x] = (int(blue), int(green), int(red))


def _paint_curve(
    canvas: np.ndarray,
    top: int,
    bottom: int,
    times: list[float],
    values: list[float],
    color: tuple[int, int, int],
) -> None:
    if len(times) < 2:
        return
    width = canvas.shape[1]
    duration = max(times[-1], 0.1)
    peak = max(max(values), 0.05)
    points = []
    for stamp, value in zip(times, values):
        x = int(stamp / duration * (width - 1))
        y = int(bottom - (float(value) / peak) * (bottom - top - 4))
        points.append((x, y))
    for left, right in zip(points, points[1:]):
        cv2.line(canvas, left, right, color, 1, cv2.LINE_AA)


def _paint_spectrogram(canvas: np.ndarray, top: int, bottom: int, spectrum: dict[str, Any]) -> None:
    mel = spectrum.get("mel_db")
    if mel is None or mel.size == 0:
        return
    normalized = mel - mel.min()
    peak = float(normalized.max()) or 1.0
    image = np.clip(normalized / peak * 255.0, 0, 255).astype(np.uint8)
    image = cv2.applyColorMap(image, cv2.COLORMAP_MAGMA)
    image = cv2.flip(image, 0)
    resized = cv2.resize(image, (canvas.shape[1], max(1, bottom - top)))
    canvas[top:bottom, :] = resized


def _paint_markers(
    canvas: np.ndarray,
    duration: float,
    stamps: list[float],
    color: tuple[int, int, int],
    top: int,
    bottom: int,
) -> None:
    width = canvas.shape[1]
    duration = max(duration, 0.1)
    for stamp in stamps:
        x = int(max(0.0, min(stamp, duration)) / duration * (width - 1))
        cv2.line(canvas, (x, top), (x, bottom), color, 1)
