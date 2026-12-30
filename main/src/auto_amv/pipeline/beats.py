# Beat and downbeat tracking with Beat This!.
# Pre- and post-processing follow https://github.com/CPJKU/beat_this (MIT License,
# Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria;
# see models/beat_this.py for the full notice), rewritten in NumPy.
"""Beat tracking shared by the PyTorch and ONNX backends."""
from __future__ import annotations

import logging
from typing import Any, Optional

import librosa
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline import inference

logger = logging.getLogger(__name__)
SAMPLE_RATE, N_FFT, HOP, FPS = 22050, 1024, 441, 50
CHUNK, BORDER = 1500, 6


def spectrogram(waveform: np.ndarray, sr: int) -> np.ndarray:
    """Log-mel spectrogram [frames, 128] matching torchaudio's MelSpectrogram."""
    signal = np.asarray(waveform, dtype=np.float32)
    if sr != SAMPLE_RATE:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=SAMPLE_RATE)
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    padded = np.pad(signal, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    bank = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=128, fmin=30, fmax=11000, norm=None).T
    bank = bank.astype(np.float32)
    out = np.empty((len(frames), 128), np.float32)
    scale = np.float32(1.0 / np.sqrt(N_FFT))  # torchaudio normalized="frame_length"
    for at in range(0, len(frames), 2048):
        block = np.abs(np.fft.rfft(frames[at:at + 2048] * window, axis=1)).astype(np.float32) * scale
        out[at:at + 2048] = np.log1p(1000.0 * (block @ bank))
    return out


def split(spec: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    starts = [int(s) for s in range(-BORDER, len(spec) - BORDER, CHUNK - 2 * BORDER)]
    if len(spec) > CHUNK - 2 * BORDER:
        starts[-1] = len(spec) - (CHUNK - BORDER)
    chunks = []
    for start in starts:
        part = spec[max(start, 0):min(start + CHUNK, len(spec))]
        right = max(0, min(BORDER, start + CHUNK - len(spec)))
        chunks.append(np.pad(part, ((max(0, -start), right), (0, 0))))
    return chunks, starts


def merge(outputs, starts: list[int], length: int) -> np.ndarray:
    result = np.full((length, 2), -1000.0, np.float32)
    # Earlier chunks win where chunks overlap.
    for start, output in reversed(list(zip(starts, outputs))):
        inner = output[BORDER:-BORDER]
        begin = start + BORDER
        result[begin:begin + len(inner)] = inner[:length - begin]
    return result


def peaks(logits: np.ndarray) -> np.ndarray:
    padded = np.pad(logits, 3, constant_values=-np.inf)
    highest = np.lib.stride_tricks.sliding_window_view(padded, 7).max(axis=1)
    found = np.flatnonzero((logits == highest) & (logits > 0)).tolist()
    merged: list[float] = []
    count = 0
    for frame in found:
        if merged and frame - merged[-1] <= 1:
            count += 1
            merged[-1] += (frame - merged[-1]) / count
        else:
            merged.append(float(frame))
            count = 1
    return np.asarray(merged, dtype=float) / FPS


def decode(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beats, downbeats = peaks(logits[:, 0]), peaks(logits[:, 1])
    if len(beats) and len(downbeats):
        downbeats = np.unique([beats[np.abs(beats - d).argmin()] for d in downbeats])
    return beats, downbeats


def tempo(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 0.0
    gaps = np.diff(beats)
    middle = float(np.median(gaps))
    # Averaging the regular gaps removes the 20 ms quantization of a plain median.
    regular = gaps[np.abs(gaps - middle) <= 0.15 * middle]
    return 60.0 / float(regular.mean() if len(regular) else middle)


def _near(values: np.ndarray, target: float, tolerance: float = 0.15) -> np.ndarray:
    return np.abs(values - target) <= tolerance * target


def _strength(logits: np.ndarray, times: np.ndarray) -> np.ndarray:
    index = np.clip(np.round(times * FPS).astype(int), 0, len(logits) - 1)
    return np.array([logits[max(0, i - 1):i + 2].max() for i in index])


def _thin(times: np.ndarray, strength: np.ndarray, interval: float, anchors: frozenset = frozenset()) -> np.ndarray:
    """Drop beats that come too soon after the previous one, keeping anchors and stronger beats."""
    kept: list[int] = []
    for i, t in enumerate(times):
        if kept and t - times[kept[-1]] < 0.7 * interval:
            j = kept[-1]
            if (t in anchors, strength[i]) > (times[j] in anchors, strength[j]):
                kept[-1] = i
            continue
        kept.append(i)
    return times[kept]


def _fill(times: np.ndarray, interval: float, longest: int = 4) -> np.ndarray:
    out = [times[0]]
    for a, b in zip(times[:-1], times[1:]):
        steps = int(round((b - a) / interval))
        if 2 <= steps <= longest and abs((b - a) / steps - interval) <= 0.15 * interval:
            out.extend(a + (b - a) * k / steps for k in range(1, steps))
        out.append(b)
    return np.asarray(out, dtype=float)


def steady(beats: np.ndarray, downbeats: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove stray beats and settle on one tempo when the model switches between half and double time."""
    if len(beats) < 8:
        return beats, downbeats
    gaps = np.diff(beats)
    middle = float(np.median(gaps))
    fast, slow = _near(gaps, middle / 2), _near(gaps, middle * 2)
    interval = middle

    def share(mask: np.ndarray) -> float:
        # Share of the song spent at each level, so that the faster level does not win by count alone.
        return float(gaps[mask].sum() / gaps.sum())
    if share(fast) >= 0.15:
        pair = (float(gaps[fast].mean()), middle)
    elif share(slow) >= 0.15:
        pair = (middle, float(gaps[slow].mean()))
    else:
        pair = None
    if pair:
        quick, calm = pair
        quick_share, calm_share = share(_near(gaps, quick)), share(_near(gaps, calm))
        # Above 180 BPM the slower reading is the one people tap along to.
        interval = calm if 60 / quick > 180 or calm_share > quick_share else quick
    strength = _strength(logits[:, 0], beats)
    if pair and interval == pair[1]:
        # Bar lines decide which half of the beats survives.
        kept = _thin(beats, strength + np.maximum(_strength(logits[:, 1], beats), -5.0), interval)
    else:
        kept = _thin(beats, strength, interval, frozenset(downbeats.tolist()))
    kept = _fill(kept, interval)
    if len(downbeats) >= 4:
        bars = np.diff(downbeats)
        bar = float(np.median(bars))
        if pair and interval == pair[1] and bar < 3 * interval:
            bar *= 2
        downbeats = _thin(downbeats, _strength(logits[:, 1], downbeats), bar)
    if len(downbeats):
        downbeats = np.unique([kept[np.abs(kept - d).argmin()] for d in downbeats])
    return kept, downbeats


def predict(model, spec: np.ndarray) -> np.ndarray:
    chunks, starts = split(spec)
    return merge(model.run(np.stack(chunks), check_cancelled), starts, len(spec))


def track(waveform: np.ndarray, sr: int, config: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Beats of the full mix, or None when the caller should use its fallback."""
    if len(waveform) < sr * 2:
        return None
    model = inference.open_model("beat_this", config, fallback="基本拍點分析")
    if model is None:
        return None
    try:
        logits = predict(model, spectrogram(waveform, sr))
        beats, downbeats = steady(*decode(logits), logits)
    except Exception as exc:
        logger.warning("beat model failed (%s: %s)", type(exc).__name__, exc, extra={"report": True})
        inference.note("拍點模型執行失敗，已改用基本拍點分析")
        return None
    finally:
        model.close()
    if len(beats) < 4:
        inference.note("拍點模型找不到足夠的拍點，已改用基本拍點分析")
        return None
    return {"beats": beats.tolist(), "downbeats": downbeats.tolist(), "bpm": tempo(beats)}
