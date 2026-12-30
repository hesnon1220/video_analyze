from __future__ import annotations

import gc
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Callable

import numpy as np

from auto_amv.core import machine
from auto_amv.core.portable import replace_file, open_process
from auto_amv.pipeline import inference
from auto_amv.pipeline.auto_lyrics_annotation import normalize_language
from auto_amv.pipeline.auto_lyrics_web import number
from auto_amv.pipeline.stems import model_directories, writable_model_directory

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16000
_model_lock = threading.RLock()
_models: dict[tuple, object] = {}


def run_process(args: list[str], check: Callable | None = None, timeout: float = 180) -> bytes:
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        process = open_process(args, stdout=out, stderr=err, shell=False)
        deadline = time.monotonic() + timeout
        try:
            while True:
                if check:
                    check()
                try:
                    code = process.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("音訊處理逾時")
            if code:
                raise RuntimeError("無法讀取或轉換音訊")
            out.seek(0)
            return out.read()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def load_audio(path: Path, check: Callable | None = None) -> np.ndarray:
    data = run_process(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
            "-i", str(Path(path).resolve()), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1",
        ],
        check=check,
    )
    audio = np.frombuffer(data, dtype="<f4").copy()
    return np.nan_to_num(audio)


def _clean_filename(name: str) -> tuple[str, str]:
    stem = Path(str(name).replace("\\", "/").split("/")[-1]).stem
    stem = re.sub(r"^\s*\d{1,3}[\s._-]+(?=\D)", "", stem)
    stem = re.sub(
        r"[\[(【](?:official\s*(?:video|audio|mv)?|lyrics?|lyric video|mv|hd|4k|hq|歌詞|完整版)[\])】]",
        "",
        stem,
        flags=re.I,
    )
    stem = stem.replace("_", " ").strip()
    if not stem or stem.lower() in {"audio", "music", "song", "input", "track", "bgm", "output"}:
        return "", ""
    if re.fullmatch(r"[a-fA-F0-9]{16,}|[0-9a-fA-F-]{32,36}", stem):
        return "", ""
    parts = re.split(r"\s+[-–—]\s+", stem, maxsplit=1)
    if len(parts) == 2:
        return parts[1].strip()[:160], parts[0].strip()[:160]
    return stem[:160], ""


def metadata(path: Path, options: dict, config: dict, check: Callable | None = None) -> dict:
    path = Path(path)
    tags: dict[str, str] = {}
    duration = 0.0
    try:
        raw = run_process(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
                "-show_entries", "format=duration:format_tags:stream_tags",
                "-of", "json", str(path.resolve()),
            ],
            check=check,
            timeout=30,
        )
        data = json.loads(raw or b"{}")
        fmt = data.get("format") or {}
        duration = number(fmt.get("duration"))
        for stream in data.get("streams") or []:
            for key, value in (stream.get("tags") or {}).items():
                tags.setdefault(str(key).lower(), str(value))
        for key, value in (fmt.get("tags") or {}).items():
            tags[str(key).lower()] = str(value)
    except (RuntimeError, OSError, ValueError):
        pass

    original = str(options.get("original_filename") or "")
    project_id = str(options.get("project_id") or (config.get("runtime") or {}).get("project_id") or "")
    # Uploaded project audio is stored as audio.<ext>; recover its original display name.
    try:
        job_dir = path.parent.parent
        job_file = job_dir / "job.json"
        if path.parent.name == "input" and job_file.is_file():
            job = json.loads(job_file.read_text(encoding="utf-8"))
            project_id = project_id or str(job.get("project_id") or "")
            if project_id and re.fullmatch(r"[a-f0-9]{32}", project_id):
                from auto_amv.core.settings import get_settings

                project_file = get_settings().output_dir / "projects" / project_id / "project.json"
                if project_file.is_file():
                    project = json.loads(project_file.read_text(encoding="utf-8"))
                    audio = (project.get("inputs") or {}).get("audio") or {}
                    original = original or str(audio.get("original_name") or "")
    except (OSError, ValueError, AttributeError):
        pass

    file_title, file_artist = _clean_filename(original or path.name)
    subtitles = config.get("subtitles") if isinstance(config.get("subtitles"), dict) else {}
    title = options.get("title") or subtitles.get("title") or tags.get("title") or file_title
    artist = (
        options.get("artist") or subtitles.get("artist") or tags.get("artist")
        or tags.get("album_artist") or (file_artist if not tags.get("title") else "")
    )
    language = normalize_language(options.get("language") or subtitles.get("language") or "auto")
    return {
        "title": str(title or "").strip()[:160],
        "artist": str(artist or "").strip()[:160],
        "language": language,
        "duration": duration,
        "project_id": project_id,
    }


class Energy:
    def __init__(self, audio: np.ndarray):
        self.hop = 0.02
        size = int(SAMPLE_RATE * self.hop)
        self.duration = len(audio) / SAMPLE_RATE
        count = int(math.ceil(len(audio) / size))
        if count:
            padded = np.pad(audio, (0, count * size - len(audio)))
            frames = padded.reshape(count, size)
            self.rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)).astype(np.float32)
        else:
            self.rms = np.zeros(0, dtype=np.float32)
        self.peak = float(np.percentile(self.rms, 95)) if len(self.rms) else 0.0
        self.threshold = max(0.0015, self.peak * 0.08)
        self.active = self.rms > self.threshold

    def silent(self) -> bool:
        return not len(self.rms) or float(np.max(self.rms)) < 0.0015 or float(np.sum(self.active)) * self.hop < 0.15

    def regions(self, gap: float = 0.5) -> list[tuple[float, float]]:
        regions: list[list[float]] = []
        for index in np.flatnonzero(self.active):
            start = float(index) * self.hop
            end = min(self.duration, start + self.hop)
            if regions and start - regions[-1][1] <= gap:
                regions[-1][1] = end
            else:
                regions.append([start, end])
        return [(a, b) for a, b in regions if b - a >= 0.08]

    def refine(self, start: float, end: float, lower: float, upper: float) -> tuple[float, float]:
        if not len(self.rms) or end <= start:
            return start, end
        hop = self.hop
        left = max(0, int(max(lower, start - 0.18) / hop))
        right = min(len(self.rms), int(math.ceil(min(end, start + 0.35) / hop)))
        best_start = start
        candidates = []
        for i in range(max(1, left), right):
            if self.active[i] and (not self.active[i - 1] or self.rms[i] > self.rms[i - 1] * 1.8 + 0.002):
                candidates.append(i * hop)
        if candidates:
            best_start = min(candidates, key=lambda t: abs(t - start))
        else:
            i = min(len(self.rms) - 1, max(0, int(start / hop)))
            if not self.active[i]:
                for j in range(i, right):
                    if self.active[j]:
                        best_start = j * hop
                        break

        tail_left = max(0, int(max(best_start + 0.05, end - 0.5) / hop))
        tail_right = min(len(self.rms), int(math.ceil(min(upper, end + 0.25) / hop)))
        best_end = end
        if tail_right > tail_left:
            active = [i for i in range(tail_left, tail_right) if self.active[i]]
            if active:
                # Follow the current vocal region and stop when its energy decays.
                first = min(active, key=lambda i: abs(i * hop - end))
                i = max(tail_left, min(int(end / hop), tail_right - 1))
                if not self.active[i]:
                    previous = [j for j in active if j <= i]
                    if previous:
                        best_end = min(self.duration, (previous[-1] + 1) * hop)
                else:
                    j = i
                    while j + 1 < tail_right and self.active[j + 1]:
                        j += 1
                    if j + 1 < tail_right:
                        best_end = min(self.duration, (j + 1) * hop)
                del first
        best_start = max(lower, min(best_start, upper))
        best_end = min(upper, max(best_end, best_start))
        if best_end <= best_start:
            return start, end
        return best_start, best_end


class _MissingPyAV(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        raise RuntimeError("PyAV is not installed; pass decoded audio samples to faster-whisper")


def _ensure_whisper_importable() -> None:
    """faster-whisper imports PyAV eagerly, but only uses it to decode files."""
    with _model_lock:
        if "av" in sys.modules or importlib.util.find_spec("av") is not None:
            return
        stub = _MissingPyAV("av")
        stub.__spec__ = importlib.machinery.ModuleSpec("av", None)
        sys.modules["av"] = stub


def _model_complete(path: Path) -> bool:
    return path.is_dir() and (path / "model.bin").is_file() and (path / "config.json").is_file()


def resolve_model(config: dict, options: dict) -> tuple[str, Path | None]:
    settings = config.get("auto_lyrics") if isinstance(config.get("auto_lyrics"), dict) else {}
    name = str(options.get("asr_model") or settings.get("asr_model") or os.environ.get("AUTO_AMV_WHISPER_MODEL") or "base")
    allowed = {
        "tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3",
        "large-v3-turbo", "turbo", "distil-large-v3",
    }
    if name not in allowed:
        raise ValueError("不支援的語音辨識模型")
    for directory in model_directories(config):
        path = directory / f"faster-whisper-{name}"
        if _model_complete(path):
            return name, path
    return name, None


class Recognizer:
    def __init__(self, config: dict, options: dict, check: Callable, warn: Callable):
        self.config = config
        self.options = options
        self.check = check
        self.warn = warn
        runtime = config.get("runtime") or {}
        gpu = options.get("enable_gpu")
        self.gpu = bool(runtime.get("enable_gpu", True) if gpu is None else gpu)
        self.threads = int(number(runtime.get("worker_threads") or runtime.get("cpu_threads"), 0))
        if machine.active_guard() is not None:
            self.threads = min(self.threads or inference.default_threads(), machine.active_guard().limits.max_workers)
        self.model = None
        self.device = "cpu"
        self.path: Path | None = None
        # CTranslate2 needs CUDA 12. The CUDA 13 runtime recognizes speech on the CPU at full precision.
        self.full_precision = inference.cuda_major() >= 13
        if self.full_precision:
            self.gpu = False

    def _load(self, device: str):
        _ensure_whisper_importable()
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model

        self.check()
        name, path = resolve_model(self.config, self.options)
        if machine.active_guard() is not None:
            fitted = machine.fit_speech_model(name, "cpu-float32" if self.full_precision else device,
                                              inference.cuda_free_memory() if device == "cuda" else None)
            if fitted != name:
                self.warn(f"記憶體不足以執行 {name} 語音模型，已改用 {fitted}")
                name, path = resolve_model(self.config, {**self.options, "asr_model": fitted})
        if path is None:
            directory = writable_model_directory(self.config)
            path = directory / f"faster-whisper-{name}"
            with _model_lock:
                if not _model_complete(path):
                    with tempfile.TemporaryDirectory(prefix=".download-", dir=directory) as temp:
                        download_model(name, output_dir=temp)
                        self.check()
                        # Copy into place; the temporary directory is removed afterwards.
                        import shutil

                        staging = directory / f".faster-whisper-{name}-{os.getpid()}-{threading.get_ident()}"
                        try:
                            shutil.copytree(temp, staging, dirs_exist_ok=True)
                            if path.exists():
                                shutil.rmtree(path)
                            replace_file(staging, path)
                        finally:
                            if staging.exists():
                                shutil.rmtree(staging, ignore_errors=True)
        self.path = path
        key = (str(path), device, self.threads)
        with _model_lock:
            if key not in _models:
                # Keep only one model in memory between jobs.
                _models.clear()
                gc.collect()
                _models[key] = WhisperModel(
                    str(path),
                    device=device,
                    compute_type="float16" if device == "cuda" else "float32" if self.full_precision else "int8",
                    cpu_threads=max(0, self.threads),
                    local_files_only=True,
                )
            self.model = _models[key]
            self.device = device
        return self.model

    def _ensure(self):
        if self.model is not None:
            return self.model
        if self.gpu and inference.preload_cuda():
            if machine.active_guard() is not None:
                free = inference.cuda_free_memory()
                if free is not None and free < machine.GIB:
                    return self._load("cpu")
            try:
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0:
                    return self._load("cuda")
            except ImportError:
                raise
            except Exception as exc:
                self.check()
                logger.warning("GPU speech model unavailable (%s)", type(exc).__name__)
                self.warn("GPU 語音辨識無法使用，已改用 CPU")
                self.gpu = False
        return self._load("cpu")

    def transcribe(self, audio: np.ndarray, language: str = "auto", prompt: str = "") -> dict:
        self.check()
        try:
            return self._transcribe(audio, language, prompt)
        except ImportError:
            raise
        except Exception as exc:
            self.check()
            if self.device != "cuda":
                raise
            logger.warning("GPU transcription failed (%s), retrying on CPU", type(exc).__name__)
            self.warn("GPU 語音辨識失敗，已改用 CPU")
            self.gpu = False
            self.model = None
            self._load("cpu")
            return self._transcribe(audio, language, prompt)

    def _transcribe(self, audio: np.ndarray, language: str, prompt: str) -> dict:
        with _model_lock:
            model = self._ensure()
            lang = normalize_language(language)
            kwargs = dict(
                language=None if lang == "auto" else lang,
                task="transcribe",
                beam_size=5,
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            if prompt:
                kwargs["initial_prompt"] = prompt[:300]
            segments, info = model.transcribe(audio, **kwargs)
            result = []
            for segment in segments:
                self.check()
                text = str(segment.text or "").strip()
                if not text:
                    continue
                no_speech = number(getattr(segment, "no_speech_prob", 0))
                avg_logprob = number(getattr(segment, "avg_logprob", 0))
                if no_speech > 0.8 and avg_logprob < -0.8:
                    continue
                confidence = max(0.0, min(1.0, math.exp(min(0.0, avg_logprob))))
                words = []
                for word in getattr(segment, "words", None) or []:
                    words.append({
                        "text": str(word.word),
                        "start": number(word.start),
                        "end": number(word.end),
                        "confidence": max(0.0, min(1.0, number(word.probability, confidence))),
                    })
                result.append({
                    "text": text,
                    "start": number(segment.start),
                    "end": number(segment.end),
                    "confidence": confidence,
                    "words": words,
                })
            detected = normalize_language(getattr(info, "language", None) or lang)
            return {"segments": result, "language": detected if lang == "auto" else lang}

    def force_align(self, audio: np.ndarray, lines: list[dict], language: str) -> list[dict]:
        """Align known text to Whisper cross-attention within each recognized time window."""
        if self.model is None or not lines:
            return []
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer

        result: list[dict] = []
        with _model_lock:
            model = self.model
            lang = normalize_language(language)
            if lang == "auto":
                return []
            tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=lang)
            groups: list[list[dict]] = []
            for line in lines:
                if groups:
                    group = groups[-1]
                    if line["end"] - group[0]["start"] <= 26 and sum(len(x["text"]) for x in group) + len(line["text"]) < 180:
                        group.append(line)
                        continue
                groups.append([line])
            for group in groups:
                self.check()
                start = max(0.0, group[0]["start"] - 0.25)
                end = min(len(audio) / SAMPLE_RATE, group[-1]["end"] + 0.25, start + 29.5)
                if end - start < 0.2:
                    continue
                chunk = audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]
                separator = "" if lang in {"ja", "zh"} else " "
                text = separator.join(str(line["text"]) for line in group)
                tokens = tokenizer.encode((" " if lang not in {"ja", "zh"} else "") + text)
                if not tokens or len(tokens) > 400:
                    continue
                try:
                    features = model.feature_extractor(chunk)
                    frames = min(features.shape[-1], 3000)
                    encoded = model.encode(pad_or_trim(features))
                    aligned = model.find_alignment(tokenizer, [tokens], encoded, frames)
                    words = aligned[0] if aligned else []
                    for word in words:
                        ws = start + number(word.get("start"))
                        we = start + number(word.get("end"))
                        result.append({
                            "text": str(word.get("word") or ""),
                            "start": max(start, min(end, ws)),
                            "end": max(start, min(end, we)),
                            "confidence": max(0.0, min(1.0, number(word.get("probability"), 0.5))),
                        })
                except Exception as exc:
                    self.check()
                    logger.warning("Whisper forced alignment unavailable (%s)", type(exc).__name__)
                    return []
        return result
