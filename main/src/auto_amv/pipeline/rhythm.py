from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline.probe import probe_media
from auto_amv.pipeline.structure import detect_sections


def analyze_rhythm(
    audio_path: Path,
    config: dict[str, Any],
    analysis_audio: Optional[Path] = None,
) -> dict[str, Any]:
    settings = config.get("rhythm", {})
    sample_rate = int(settings.get("sample_rate", 22050))
    hop_length = int(settings.get("hop_length", 512))

    probe = probe_media(audio_path)
    source_path = analysis_audio if analysis_audio and analysis_audio.exists() else audio_path
    waveform, sr = librosa.load(str(source_path), sr=sample_rate, mono=True)
    duration = float(probe["duration"] or (len(waveform) / sr))
    check_cancelled()
    beat_times, tempo_value, beat_source = _detect_beats(waveform, sr, hop_length, config)
    check_cancelled()
    onset_env = librosa.onset.onset_strength(y=waveform, sr=sr, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        units="frames",
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=waveform, hop_length=hop_length)[0]
    check_cancelled()
    vocal_activity = _vocal_activity(waveform, sr, hop_length)

    isolated = source_path.resolve() != audio_path.resolve()
    rhythm = {
        "duration": duration,
        "sample_rate": sr,
        "bpm": round(tempo_value, 2),
        "beat_times": [round(float(item), 3) for item in beat_times],
        "onset_times": [round(float(item), 3) for item in onset_times if 0 <= float(item) <= duration],
        "onset_mean": float(np.mean(onset_env)) if len(onset_env) else 0.0,
        "rms_mean": float(np.mean(rms)) if len(rms) else 0.0,
        "energy_curve": _downsample_curve(rms, sr, hop_length, duration),
        "vocal_activity": _downsample_curve(vocal_activity, sr, hop_length, duration),
        "analysis_source": "vocals" if isolated else "mix",
        "vocals_isolated": isolated,
        "beat_source": beat_source,
    }
    features = config.get("features") or {}
    if features.get("structure", True):
        check_cancelled()
        structure = detect_sections(rhythm, config)
        rhythm["sections"] = structure["sections"]
        rhythm["structure_source"] = structure["structure_source"]
    else:
        rhythm["sections"] = []
        rhythm["structure_source"] = "disabled"
    return rhythm


def _detect_beats(
    waveform: np.ndarray,
    sr: int,
    hop_length: int,
    config: dict[str, Any],
) -> tuple[list[float], float, str]:
    runtime = config.get("runtime") or {}
    if runtime.get("enable_beat_this"):
        modeled = _beat_this_beats(waveform, sr)
        if modeled is not None:
            return modeled
    tempo, beat_frames = librosa.beat.beat_track(y=waveform, sr=sr, hop_length=hop_length)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    tempo_value = float(np.atleast_1d(tempo)[0]) if tempo is not None else 0.0
    return [float(item) for item in beat_times.tolist()], tempo_value, "librosa"


def _beat_this_beats(waveform: np.ndarray, sr: int) -> Optional[tuple[list[float], float, str]]:
    try:
        from beat_this.inference import Audio2Beats  # type: ignore
    except Exception:
        return None
    try:
        tracker = Audio2Beats(checkpoint_path="final0", device="cpu")
        beats, _downbeats = tracker(waveform, sr)
        beat_times = [float(item) for item in list(beats)]
        if len(beat_times) >= 2:
            intervals = np.diff(beat_times)
            bpm = 60.0 / float(np.median(intervals)) if len(intervals) else 0.0
        else:
            bpm = 0.0
        return beat_times, bpm, "beat_this"
    except Exception:
        return None


def _vocal_activity(waveform: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    spectrum = np.abs(librosa.stft(waveform, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr)
    band = (freqs >= 300) & (freqs <= 3400)
    if not np.any(band):
        return np.zeros(spectrum.shape[1], dtype=float)
    vocal = spectrum[band].mean(axis=0)
    peak = float(np.max(vocal)) if len(vocal) else 0.0
    if peak <= 1e-8:
        return np.zeros_like(vocal)
    return vocal / peak


def _downsample_curve(
    values: np.ndarray,
    sr: int,
    hop_length: int,
    duration: float,
    step_sec: float = 0.25,
) -> list[dict[str, float]]:
    if values is None or len(values) == 0:
        return []
    times = librosa.frames_to_time(np.arange(len(values)), sr=sr, hop_length=hop_length)
    step = max(1, int(round(step_sec * sr / max(hop_length, 1))))
    curve = []
    for index in range(0, len(values), step):
        timestamp = float(times[index])
        if timestamp > duration:
            break
        curve.append({"time": round(timestamp, 3), "value": round(float(values[index]), 5)})
    return curve
