from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

from auto_amv.pipeline.probe import probe_media


def analyze_rhythm(audio_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    settings = config.get("rhythm", {})
    sample_rate = int(settings.get("sample_rate", 22050))
    hop_length = int(settings.get("hop_length", 512))

    probe = probe_media(audio_path)
    waveform, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    duration = float(probe["duration"] or (len(waveform) / sr))
    tempo, beat_frames = librosa.beat.beat_track(y=waveform, sr=sr, hop_length=hop_length)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
    onset_env = librosa.onset.onset_strength(y=waveform, sr=sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=waveform, hop_length=hop_length)[0]

    tempo_value = float(np.atleast_1d(tempo)[0]) if tempo is not None else 0.0
    return {
        "duration": duration,
        "sample_rate": sr,
        "bpm": round(tempo_value, 2),
        "beat_times": [round(float(item), 3) for item in beat_times.tolist()],
        "onset_mean": float(np.mean(onset_env)) if len(onset_env) else 0.0,
        "rms_mean": float(np.mean(rms)) if len(rms) else 0.0,
    }
