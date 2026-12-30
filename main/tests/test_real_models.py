"""Real analysis models. Set AUTO_AMV_TEST_MODELS to a folder holding the files of model_catalog.json.

The backend follows the runtime: PyTorch where it is installed, ONNX Runtime otherwise.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_amv.pipeline import beats, inference, semantic, shot_model, text_detect

REAL = os.environ.get("AUTO_AMV_TEST_MODELS", "")
pytestmark = pytest.mark.skipif(not REAL, reason="AUTO_AMV_TEST_MODELS is not set")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        if not inference.cuda_available():
            pytest.skip("CUDA is unavailable")
        free = inference.cuda_free_memory()
        if free is not None and free < 2 * 1024 ** 3:
            pytest.skip("not enough free GPU memory")
    return request.param


def _config(device):
    return {"runtime": {"models_dir": REAL, "enable_gpu": device == "cuda"}}


def _open(name, device):
    model = inference.open_model(name, _config(device))
    assert model is not None, f"{name} is missing from {REAL}"
    assert model.device == device
    return model


def test_text_detector(device):
    detector = text_detect.open_detector(_config(device))
    assert detector is not None and detector.device == device
    blank = np.full((360, 640, 3), (90, 120, 60), np.uint8)
    sign = blank.copy()
    cv2.putText(sign, "STATION EXIT", (60, 200), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 5, cv2.LINE_AA)
    empty, found = detector.scan([blank, sign])
    assert text_detect.judge(empty) == 0.0
    assert text_detect.judge(found) == text_detect.SCORE_STRONG
    assert detector.detector.device == detector.recognizer.device == device
    detector.close()


def test_shot_model(device):
    rng = np.random.default_rng(1)

    def shot(n):
        base = rng.integers(0, 256, (3, 6, 3)).astype(np.uint8).repeat(9, 0).repeat(8, 1)
        return np.stack([base] * n)

    frames = np.concatenate([shot(60), shot(60)])
    model = _open("transnet", device)
    found = shot_model.find_transitions(shot_model.predict(model, frames), frames, 24.0)
    model.close()
    assert len(found) == 1 and abs(found[0]["time"] - 2.5) < 0.1


def test_beat_model(device):
    sr = beats.SAMPLE_RATE
    audio = np.zeros(sr * 20, np.float32)
    hit = np.arange(int(0.15 * sr)) / sr
    kick = np.sin(2 * np.pi * (60 + 80 * np.exp(-hit * 30)) * hit) * np.exp(-hit * 25)
    snare = np.random.default_rng(3).standard_normal(len(hit)) * np.exp(-hit * 30)
    for i in range(40):
        at = i * sr // 2
        audio[at:at + len(hit)] += (0.8 if i % 4 == 0 else 0.4) * kick if i % 2 == 0 else 0.4 * snare
    model = _open("beat_this", device)
    found, _ = beats.decode(beats.predict(model, beats.spectrogram(audio, sr)))
    model.close()
    assert len(found) > 25 and abs(beats.tempo(found) - 120) < 3


def test_semantic_models(device):
    sky = np.full((360, 640, 3), (235, 160, 70), np.uint8)
    cv2.ellipse(sky, (200, 120), (90, 35), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(sky, (450, 220), (110, 40), 0, 0, 360, (255, 255, 255), -1)
    night = np.full((360, 640, 3), (40, 10, 5), np.uint8)
    for x, y in np.random.default_rng(0).integers(0, (640, 360), (200, 2)):
        cv2.circle(night, (int(x), int(y)), 1, (255, 255, 255), -1)
    model = _open("semantic", device)
    images = semantic.encode_images(model, [semantic.pixels(sky), semantic.pixels(night)])
    model.close()
    assert images.shape == (2, 768) and np.isfinite(images).all()
    assert semantic.describe(images[0], {"motion": 0.0})["tags"]
    texts = semantic.encode_texts(["a blue sky with white clouds", "stars in the night sky"], _config(device))
    scores = texts @ images.T
    assert scores[0, 0] > scores[0, 1] and scores[1, 1] > scores[1, 0]


def test_backends_agree():
    """Only meaningful where both formats and PyTorch are present."""
    if not inference.torch_available():
        pytest.skip("PyTorch is not installed")
    from auto_amv.pipeline import torch_runtime
    from auto_amv.pipeline.stems import onnx_model_directories

    rng = np.random.default_rng(0)
    samples = {"transnet": rng.integers(0, 256, (1, 100, 27, 48, 3)).astype(np.uint8),
               "beat_this": rng.random((1, 300, 128)).astype(np.float32) * 4,
               "semantic": rng.uniform(-1, 1, (1, 3, 224, 224)).astype(np.float32)}
    for name, sample in samples.items():
        outputs = []
        for backend, cls in (("torch", torch_runtime.TorchModel), ("onnx", inference.OnnxModel)):
            spec = inference.bundle(name, backend)
            path = inference.find_model(spec.files[0], onnx_model_directories(_config("cpu")))
            if path is None:
                pytest.skip(f"{spec.files[0].filename} is missing")
            model = cls(spec, Path(path), False)
            outputs.append(model.run(sample))
            model.close()
        assert np.abs(outputs[0] - outputs[1]).max() < 0.05, name
