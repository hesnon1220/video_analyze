import hashlib
import io
import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import soundfile

from auto_amv.api.analysis import _character_method
from auto_amv.core.cancellation import JobCancelled
from auto_amv.core.resources import apply_thread_limits
from auto_amv.pipeline import auto_lyrics_audio, capabilities, detection, inference, mdx, stems


class FakeSession:
    def __init__(self, output=None, size=64, fail=False):
        self.output, self.size, self.fail, self.calls = output, size, fail, 0

    def get_inputs(self):
        return [SimpleNamespace(name="in", shape=[1, 3, self.size, self.size])]

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, len(detection.make_grid(self.size)[0]), 85])]

    def run(self, _, feed):
        self.calls += 1
        if self.fail:
            raise RuntimeError("device lost")
        return [feed["in"] if self.output is None else self.output]


def detector_output(size=64, cls=0, conf=0.9):
    """One 16x16 box centred at (36, 20) in model pixels."""
    grid, _ = detection.make_grid(size)
    out = np.zeros((1, len(grid), 85), dtype=np.float32)
    out[0, 20, :4] = [0.5, 0.5, np.log(2), np.log(2)]
    out[0, 20, 4] = 1.0
    out[0, 20, 5 + cls] = conf
    return out


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    sessions = {}

    def create(path, device="cpu", **_):
        result = sessions[device]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(inference, "runtime_available", lambda: True)
    monkeypatch.setattr(inference, "cuda_available", lambda: True)
    monkeypatch.setattr(inference, "create_session", create)
    monkeypatch.setattr(detection, "_detectors", {})
    models = tmp_path / "models"
    models.mkdir()
    for spec in (inference.DETECTOR_MODEL, inference.SEPARATOR_MODEL):
        (models / spec.filename).write_bytes(b"model")
    return SimpleNamespace(sessions=sessions, models=models, config={"runtime": {"models_dir": str(models)}})


def make_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (128, 64))
    for _ in range(16):
        writer.write(np.full((64, 128, 3), 90, dtype=np.uint8))
    writer.release()
    return path


SCENES = [{"id": i, "start_time": i * 0.5, "end_time": i * 0.5 + 0.5} for i in range(4)]


# --- shared inference ---

def test_missing_cuda_libraries_disable_gpu(monkeypatch):
    monkeypatch.setattr(inference, "_cuda_ready", None)
    monkeypatch.setattr(inference, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(inference, "_load_cuda_libraries", lambda: False)
    assert inference.preload_cuda() is False
    assert capabilities.cuda_available() is False
    with pytest.raises(Exception):
        inference.create_session(Path("unused.onnx"), "cuda")


def test_low_gpu_memory_refuses_cuda(monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(inference, "cuda_available", lambda: True)
    monkeypatch.setattr(inference, "cuda_free_memory", lambda: 100)
    with pytest.raises(RuntimeError, match="GPU memory"):
        inference.create_session(Path("unused.onnx"), "cuda", gpu_memory=1000)


def test_thread_limit_reaches_inference(monkeypatch):
    monkeypatch.setattr(inference, "_threads", 4)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, "4")
    apply_thread_limits(2)
    assert inference._threads == 2


def test_model_download_verifies_checksum(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTO_AMV_MODEL_DOWNLOAD", "true")
    monkeypatch.setattr(inference, "_download_failures", {})
    monkeypatch.setattr(inference.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"weights"))
    bad = inference.ModelSpec("bad.onnx", "https://example.invalid/bad", "0" * 64)
    assert inference.ensure_model(bad, [tmp_path], lambda: tmp_path) is None
    assert list(tmp_path.iterdir()) == []

    good = inference.ModelSpec("good.onnx", "https://example.invalid/good", hashlib.sha256(b"weights").hexdigest())

    def stop():
        raise RuntimeError("out of time")

    with pytest.raises(RuntimeError, match="out of time"):
        inference.ensure_model(good, [tmp_path], lambda: tmp_path, stop)
    assert list(tmp_path.iterdir()) == []
    assert inference.ensure_model(good, [tmp_path], lambda: tmp_path).read_bytes() == b"weights"


def test_capabilities_keep_legacy_keys(fake_runtime, tmp_path):
    found = capabilities.detect_capabilities(fake_runtime.models)
    assert found["yolo"] and found["demucs"] and found["cuda"]
    missing = capabilities.detect_capabilities(tmp_path / "none")
    assert not missing["yolo"] and not missing["demucs"]


def test_legacy_settings_and_results_still_load(monkeypatch):
    from auto_amv.core.settings import get_settings

    monkeypatch.setenv("AUTO_AMV_ENABLE_YOLO", "true")
    monkeypatch.setenv("AUTO_AMV_ENABLE_DEMUCS", "true")
    settings = get_settings()
    assert settings.enable_yolo and settings.enable_demucs
    assert _character_method([{"character_method": "center"}, {"character_method": "yolo"}]) == "yolo"
    assert _character_method([{"character_method": "yolox"}]) == "yolox"


# --- detection ---

@pytest.mark.parametrize("height,width", [(64, 128), (256, 192), (32, 32)])
def test_detector_maps_boxes_to_frame(fake_runtime, height, width):
    fake_runtime.sessions["cpu"] = FakeSession(detector_output())
    detector = detection.PersonDetector(Path("m.onnx"), False)
    (x1, y1, x2, y2, conf), = detector.detect(np.zeros((height, width, 3), np.uint8))
    scale = max(height, width) / 64
    assert (x1, y1, x2, y2) == pytest.approx(tuple(v * scale for v in (28, 12, 44, 28)), abs=0.01)
    assert conf == pytest.approx(0.9)


def test_preprocess_letterboxes_top_left():
    batch, ratio = detection.preprocess(np.full((50, 100, 3), 200, np.uint8), 64)
    assert batch.shape == (1, 3, 64, 64) and ratio == pytest.approx(0.64)
    assert batch[0, 0, 0, 0] == 200 and batch[0, 0, 40, 0] == 114


def test_detector_ignores_other_classes_and_merges_duplicates(fake_runtime):
    frame = np.zeros((64, 64, 3), np.uint8)
    fake_runtime.sessions["cpu"] = FakeSession(detector_output(cls=2))
    detector = detection.PersonDetector(Path("m.onnx"), False)
    assert detection._person_score(detector, frame) == 0.15

    out = detector_output()
    out[0, 21] = out[0, 20]
    out[0, 21, 0] = -0.5
    detector.session = FakeSession(out)
    assert len(detector.detect(frame)) == 1
    assert detection._person_score(detector, frame) == pytest.approx(0.35 + 0.35 * 0.9 + 0.8 / 16, abs=1e-3)


@pytest.mark.parametrize("gpu", [RuntimeError("no memory"), FakeSession(fail=True)])
def test_detector_falls_back_to_cpu(fake_runtime, gpu):
    fake_runtime.sessions.update(cuda=gpu, cpu=FakeSession(detector_output()))
    detector = detection.PersonDetector(Path("m.onnx"), True)
    assert len(detector.detect(np.zeros((64, 64, 3), np.uint8))) == 1
    assert detector.device == "cpu"


def test_detector_respects_gpu_switch_and_threads(fake_runtime):
    fake_runtime.sessions.update(cuda=FakeSession(detector_output()), cpu=FakeSession(detector_output()))
    detector = detection._load_detector(fake_runtime.config)
    assert detector.device == "cuda"
    fake_runtime.config["runtime"]["enable_gpu"] = False
    assert detection._load_detector(fake_runtime.config).device == "cpu"
    frame = np.zeros((64, 64, 3), np.uint8)
    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(lambda _: detection._person_score(detector, frame), range(16)))) == 1


def test_score_characters_with_detector_and_broken_model(fake_runtime, tmp_path):
    video = make_video(tmp_path / "v.mp4")
    config = {"runtime": {"models_dir": str(fake_runtime.models), "enable_yolo": True, "enable_gpu": False,
                          "worker_threads": 2}}
    fake_runtime.sessions["cpu"] = RuntimeError("corrupt")
    assert {s["character_method"] for s in detection.score_characters(video, SCENES, config)} == {"center"}
    fake_runtime.sessions["cpu"] = FakeSession(detector_output())
    assert {s["character_method"] for s in detection.score_characters(video, SCENES, config)} == {"yolox"}


# --- separation ---

def tone(seconds, rate=mdx.SAMPLE_RATE):
    t = np.arange(int(seconds * rate)) / rate
    wave = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack((wave, wave * 0.5))


def test_stft_round_trip():
    chunk = tone(mdx.CHUNK / mdx.SAMPLE_RATE + 0.1)[:, :mdx.CHUNK]
    inner = slice(mdx.TRIM, -mdx.TRIM)
    assert np.abs(mdx.istft(mdx.stft(chunk)) - chunk)[:, inner].max() < 1e-3


def test_separation_is_seamless_across_chunks():
    mix = tone(11)
    out = mdx.separate(mix, lambda spec: spec)
    assert out.shape == mix.shape
    inner = slice(mdx.TRIM, -mdx.TRIM)
    assert np.abs(out - mix * mdx.GAIN)[:, inner].max() < 2e-3


def test_separation_handles_short_and_silent_audio():
    assert mdx.separate(tone(0.001), lambda s: s).shape == (2, 44)
    assert mdx.separate(np.zeros((2, 0), np.float32), lambda s: s).shape == (2, 0)
    silent = mdx.separate(np.zeros((2, 5000), np.float32), lambda s: pytest.fail("no inference for silence"))
    assert not silent.any()


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    soundfile.write(str(path), tone(1.0, 22050)[0], 22050)
    return path


@needs_ffmpeg
def test_isolate_vocals_writes_stem_and_ignores_legacy_cache(fake_runtime, song, tmp_path, monkeypatch):
    fake_runtime.sessions["cuda"] = FakeSession()
    work = tmp_path / "work"
    legacy = work / "stems" / f"htdemucs-{stems.audio_hash(song)}" / "vocals.wav"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"old")
    result = stems.isolate_vocals(song, work, True, config=fake_runtime.config)
    assert result.parent.name.startswith(mdx.MODEL_NAME)
    info = soundfile.info(str(result))
    assert (info.samplerate, info.channels) == (44100, 2)
    assert abs(info.frames - 44100) < 100
    assert json.loads((result.parent / "cache.json").read_text())["device"] == "cuda"

    release = threading.Event()
    stalled = FakeSession()
    stalled.run = lambda _, feed: release.wait(10) and [feed["in"]]
    fake_runtime.sessions.update(cuda=stalled, cpu=FakeSession())
    monkeypatch.setattr(stems, "GPU_SLOW_CHUNK_SEC", 0.1)
    try:
        result = stems.isolate_vocals(song, tmp_path / "slow", True, config=fake_runtime.config)
    finally:
        release.set()
    assert json.loads((result.parent / "cache.json").read_text())["device"] == "cpu"


@needs_ffmpeg
def test_isolation_cancel_timeout_and_failure_leave_nothing(fake_runtime, song, tmp_path):
    work = tmp_path / "work"
    session = fake_runtime.sessions["cpu"] = FakeSession()

    def cancel():
        if session.calls:
            raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        stems.isolate_vocals(song, work, True, enable_gpu=False, cancel=cancel, config=fake_runtime.config)
    assert list((work / "stems").iterdir()) == []
    assert stems.isolate_vocals(song, work, True, timeout_sec=0, enable_gpu=False, config=fake_runtime.config) is None
    fake_runtime.sessions.update(cuda=FakeSession(fail=True), cpu=FakeSession(fail=True))
    assert stems.isolate_vocals(song, work, True, config=fake_runtime.config) is None
    assert list((work / "stems").iterdir()) == []


def test_isolation_without_model_returns_none(song, tmp_path):
    config = {"runtime": {"models_dir": str(tmp_path / "none")}}
    assert stems.isolate_vocals(song, tmp_path / "work", True, config=config) is None


# --- recognition without PyAV ---

def test_whisper_imports_without_pyav(monkeypatch):
    pytest.importorskip("ctranslate2")
    monkeypatch.delitem(sys.modules, "av", raising=False)
    monkeypatch.setattr(auto_lyrics_audio.importlib.util, "find_spec", lambda name: None)
    auto_lyrics_audio._ensure_whisper_importable()
    try:
        with pytest.raises(RuntimeError, match="PyAV"):
            sys.modules["av"].open("x.wav")
    finally:
        if isinstance(sys.modules.get("av"), auto_lyrics_audio._MissingPyAV):
            del sys.modules["av"]
    monkeypatch.undo()
    auto_lyrics_audio._ensure_whisper_importable()
    from faster_whisper import WhisperModel  # noqa: F401


# --- real models: set AUTO_AMV_TEST_MODELS to a folder holding them ---

REAL = os.environ.get("AUTO_AMV_TEST_MODELS", "")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if not REAL:
        pytest.skip("AUTO_AMV_TEST_MODELS is not set")
    if request.param == "cuda" and not inference.cuda_available():
        pytest.skip("CUDA is unavailable")
    return request.param


def test_real_detector(device):
    detector = detection.PersonDetector(Path(REAL) / inference.DETECTOR_MODEL.filename, device == "cuda")
    assert detector.device == device
    assert detector.detect(np.zeros((360, 640, 3), np.uint8)) == []


@needs_ffmpeg
def test_real_separator(device, song, tmp_path):
    config = {"runtime": {"models_dir": REAL}}
    free = inference.cuda_free_memory() if device == "cuda" else None
    if free is not None and free < stems.GPU_MIN_MEMORY:
        pytest.skip("not enough free GPU memory")
    result = stems.isolate_vocals(song, tmp_path, True, enable_gpu=device == "cuda", config=config)
    assert json.loads((result.parent / "cache.json").read_text())["device"] == device
    assert abs(soundfile.info(str(result)).frames - 44100) < 100


def test_real_recognizer(device):
    config = {"runtime": {"models_dir": REAL, "enable_gpu": device == "cuda"}}
    recognizer = auto_lyrics_audio.Recognizer(config, {}, lambda: None, lambda message: None)
    audio = tone(2.0, 16000)[0]
    assert "segments" in recognizer.transcribe(audio, "en")
    assert recognizer.device == ("cpu" if inference.cuda_major() >= 13 else device)
