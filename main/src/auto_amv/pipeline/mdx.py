"""Vocal separation with the UVR MDX-Net model."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Optional

import numpy as np

from auto_amv.pipeline.inference import SEPARATOR_MODEL as MODEL

SAMPLE_RATE = 44100
N_FFT = 7680
HOP = 1024
BINS = 3072
FRAMES = 256
CHUNK = HOP * (FRAMES - 1)
TRIM = N_FFT // 2
OVERLAP = 0.25
GAIN = 1.021

MODEL_NAME = "uvr-mdx-voc-ft"


@lru_cache(maxsize=1)
def _window() -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


@lru_cache(maxsize=1)
def _envelope() -> np.ndarray:
    envelope = np.zeros(CHUNK + N_FFT, dtype=np.float32)
    squared = _window() ** 2
    for i in range(FRAMES):
        envelope[i * HOP:i * HOP + N_FFT] += squared
    return envelope


def stft(chunk: np.ndarray) -> np.ndarray:
    """(2, CHUNK) -> (1, 4, BINS, FRAMES) ordered left re/im, right re/im."""
    padded = np.pad(chunk, ((0, 0), (N_FFT // 2, N_FFT // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT, axis=1)[:, ::HOP]
    spectrum = np.fft.rfft(frames * _window(), axis=2)[:, :, :BINS].transpose(0, 2, 1)
    out = np.empty((2, 2, BINS, FRAMES), dtype=np.float32)
    out[:, 0] = spectrum.real
    out[:, 1] = spectrum.imag
    return out.reshape(1, 4, BINS, FRAMES)


def istft(spec: np.ndarray) -> np.ndarray:
    parts = spec.reshape(2, 2, BINS, FRAMES)
    spectrum = np.zeros((2, FRAMES, N_FFT // 2 + 1), dtype=np.complex64)
    spectrum[:, :, :BINS].real = parts[:, 0].transpose(0, 2, 1)
    spectrum[:, :, :BINS].imag = parts[:, 1].transpose(0, 2, 1)
    frames = np.fft.irfft(spectrum, n=N_FFT, axis=2).astype(np.float32) * _window()
    out = np.zeros((2, CHUNK + N_FFT), dtype=np.float32)
    for i in range(FRAMES):
        out[:, i * HOP:i * HOP + N_FFT] += frames[:, i]
    out /= np.maximum(_envelope(), 1e-8)
    return out[:, N_FFT // 2:N_FFT // 2 + CHUNK]


def separate(mix: np.ndarray, predict: Callable[[np.ndarray], np.ndarray],
             check: Optional[Callable[[], None]] = None) -> np.ndarray:
    """Separate a (2, samples) float32 mix using overlapping windows."""
    length = mix.shape[1]
    if length == 0:
        return np.zeros_like(mix)
    peak = float(np.max(np.abs(mix)))
    if peak < 1e-5:
        return np.zeros_like(mix)
    scale = 0.9 / peak
    step = int((1 - OVERLAP) * CHUNK)
    body = CHUNK - 2 * TRIM
    tail = body + TRIM - length % body
    padded = np.pad(mix * scale, ((0, 0), (TRIM, tail)))
    total = padded.shape[1]
    result = np.zeros_like(padded)
    weight = np.zeros(total, dtype=np.float32)
    for start in range(0, total, step):
        if check:
            check()
        end = min(start + CHUNK, total)
        size = end - start
        piece = padded[:, start:end]
        if size < CHUNK:
            piece = np.pad(piece, ((0, 0), (0, CHUNK - size)))
        spec = stft(piece)
        spec[:, :, :3, :] = 0
        wave = istft(predict(spec))[:, :size]
        fade = np.maximum(np.hanning(size).astype(np.float32), 1e-3)
        result[:, start:end] += wave * fade
        weight[start:end] += fade
        if end == total:
            break
    vocals = result[:, TRIM:TRIM + length] / weight[TRIM:TRIM + length]
    return np.clip(vocals * (GAIN / scale), -1.0, 1.0).astype(np.float32)
