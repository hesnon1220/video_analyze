"""Compare GPU and CPU inference inside a built CUDA package.

<bundled python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV dir> <video> <audio>

Checks PyTorch and ONNX Runtime (YOLOX, UVR) on CUDA, any analysis models installed with the
package, and that speech recognition stays on the CPU at full precision.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

def correlation(a, b, tolerance: float = 1e-5) -> float:
    import numpy as np

    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return 0.0
    if np.allclose(a, b, atol=tolerance):
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def sample(shape, dtype):
    import numpy as np

    rng = np.random.default_rng(0)
    if dtype == "uint8":
        return rng.integers(0, 256, shape, dtype=np.uint8)
    if dtype == "int64":
        return rng.integers(0, 1000, shape, dtype=np.int64)
    return rng.uniform(-1, 1, shape).astype(dtype)


def compare(model, path: Path, inputs, tolerance: float = 1e-5) -> tuple[float, float, float]:
    """Run one model on both devices through the application's loader."""
    from auto_amv.pipeline import inference, torch_runtime

    loader = torch_runtime.TorchModel if model.backend == "torch" else inference.OnnxModel
    outputs, seconds = {}, {}
    for device in ("cuda", "cpu"):
        loaded = loader(model, path, device == "cuda")
        assert loaded.device == device, f"{model.name} fell back to {loaded.device}"
        if device == "cuda":
            loaded.run(inputs)
        t = time.perf_counter()
        outputs[device] = loaded.run(inputs)
        seconds[device] = time.perf_counter() - t
        assert loaded.device == device, f"{model.name} fell back to {loaded.device}"
        loaded.close()
    return correlation(outputs["cuda"], outputs["cpu"], tolerance), seconds["cuda"], seconds["cpu"]


def check_torch() -> bool:
    from auto_amv.pipeline import inference, torch_runtime

    t = time.perf_counter()
    torch = torch_runtime.load_torch()
    torch_runtime.selftest()
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, "
          f"{torch.cuda.get_device_name(0)}; self-test passed in {time.perf_counter() - t:.1f}s", flush=True)
    assert (torch.version.cuda or "").split(".")[0] == str(inference.cuda_major()), "CUDA versions differ"
    assert torch.backends.cudnn.is_available(), "cuDNN is unavailable"

    nn, F = torch.nn, torch.nn.functional

    class Probe(nn.Module):
        """The operations the analysis networks rely on."""

        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(3, 16, 3, stride=(1, 2, 2), padding=1)
            self.norm = nn.BatchNorm3d(16)
            self.flat = nn.Conv2d(16, 64, 4, stride=4)
            self.qkv, self.out = nn.Linear(64, 192), nn.Linear(64, 64)
            self.layer = nn.LayerNorm(64)

        def forward(self, x):
            x = F.relu(self.norm(self.conv(x))).mean(2)
            x = self.flat(x).flatten(2).transpose(1, 2)
            q, k, v = self.qkv(x).reshape(x.shape[0], x.shape[1], 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
            h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
            return F.gelu(self.layer(x + self.out(h)), approximate="tanh")

    from safetensors.torch import save_file

    torch.manual_seed(0)
    module = types.ModuleType("auto_amv.pipeline.models._gpu_check")
    module.Probe = Probe
    sys.modules[module.__name__] = module
    weights = {k: v.contiguous() for k, v in Probe().state_dict().items()}
    inputs = sample((4, 3, 8, 64, 64), "float32")
    ok = True
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "probe.safetensors"
        save_file(weights, str(path))
        for half, limit in ((False, 0.999), (True, 0.99)):
            model = inference.ModelBundle("probe", "probe", "torch", (), 256 << 20, 4, "_gpu_check:Probe", half)
            corr, gpu_s, cpu_s = compare(model, path, inputs)
            print(f"torch {'float16' if half else 'float32'}: cuda {gpu_s * 1000:.1f} ms, cpu {cpu_s * 1000:.1f} ms, "
                  f"correlation {corr:.5f}", flush=True)
            ok = ok and corr > limit
    del sys.modules[module.__name__]
    return ok


def catalog_input(model, paths: list[Path], frames: list, audio: Path):
    """Inputs prepared as the application prepares them, or None for an unknown model."""
    import cv2
    import numpy as np

    picked = [frames[0], frames[len(frames) // 2]]
    if model.network == "transnetv2:TransNetV2":
        from auto_amv.pipeline import shot_model

        small = [cv2.resize(f, shot_model.SIZE)[..., ::-1] for f in frames]
        # Hold each picture for a while so that the window contains clear cuts.
        return np.stack([[small[(w * 7 + i // 20 * 5) % len(small)] for i in range(shot_model.WINDOW)]
                         for w in range(2)])
    if model.network == "beat_this:BeatThis":
        import librosa
        from auto_amv.pipeline import beats

        wave, rate = librosa.load(str(audio), sr=beats.SAMPLE_RATE, mono=True, duration=20)
        spec = beats.spectrogram(wave, rate)
        spec = np.resize(spec, (1000, spec.shape[1]))
        return np.stack([spec[:500], spec[500:]])
    if model.network == "siglip:VisionEncoder":
        from auto_amv.pipeline import semantic

        return semantic.to_input(np.stack([semantic.pixels(f) for f in picked]))
    if model.network == "siglip:TextEncoder":
        from auto_amv.pipeline import semantic

        return semantic.Tokenizer(paths[1])(["a girl running in the rain", "夜空に光る星"])
    if model.name in ("text_detect", "text_rec"):
        from auto_amv.pipeline import text_detect

        card = np.full((448, 800, 3), 255, np.uint8)
        cv2.putText(card, "AUTO AMV 2026", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 5, cv2.LINE_AA)
        if model.name == "text_detect":
            size = text_detect.input_size(800, 448)
            return np.stack([text_detect.prepare(f, size) for f in (card, picked[0])])
        pieces = [card[180:260, 70:650], card[180:260, 70:300]]
        return np.stack([(cv2.resize(p, (320, 48)).astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)
                         for p in pieces])
    if model.backend == "onnx":
        from auto_amv.pipeline import inference

        spec = inference.create_session(paths[0], "cpu").get_inputs()[0]
        guess = (2, 3, 64, 320)
        shape = tuple(d if isinstance(d, int) else guess[min(i, 3)] for i, d in enumerate(spec.shape))
        return sample(shape, {"tensor(int64)": "int64", "tensor(uint8)": "uint8"}.get(spec.type, "float32"))
    return None


def check_catalog(models: Path, frames: list, audio: Path) -> bool:
    """Compare every analysis model present in the package."""
    from auto_amv.pipeline import inference

    if not inference.CATALOG.is_file():
        return True
    ok = True
    for name, entry in inference.load_catalog().items():
        model = inference.bundle(name)
        paths = [models / spec.filename for spec in model.files]
        if not all(inference.verified(spec, path) for spec, path in zip(model.files, paths)):
            if "cuda" in (entry.get("install") or []):
                print(f"{name}: model files are missing or damaged")
                ok = False
            continue
        inputs = catalog_input(model, paths, frames, audio)
        if inputs is None:
            print(f"{name}: no sample input known for {model.network}, skipped")
            continue
        # Outputs that are nearly constant, such as a video without cuts, need not correlate.
        corr, gpu_s, cpu_s = compare(model, paths[0], inputs, 1e-3)
        print(f"{name} ({model.backend}): cuda {gpu_s * 1000:.1f} ms, cpu {cpu_s * 1000:.1f} ms, "
              f"correlation {corr:.5f}", flush=True)
        ok = ok and corr > 0.99
    return ok


def main() -> int:
    home, video, audio = (Path(a).resolve() for a in sys.argv[1:4])
    app = json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))["app"]
    sys.path.insert(0, str(home / "components" / "app" / app / "main" / "src"))
    from auto_amv.desktop import launcher

    layout = launcher.load_layout(home)
    launcher.prepare_folders(layout)
    launcher.enter_environment(layout, dict(os.environ))

    import cv2
    import numpy as np
    import soundfile
    from auto_amv.pipeline import auto_lyrics_audio as asr, detection, inference, stems

    if not inference.cuda_available():
        print("CUDA is unavailable")
        return 1
    if not inference.torch_available():
        print("PyTorch is missing from this runtime")
        return 1
    import onnxruntime
    print(f"CUDA {inference.cuda_major()} libraries, onnxruntime {onnxruntime.__version__}, "
          f"free GPU memory: {(inference.cuda_free_memory() or 0) / 2**30:.1f} GiB", flush=True)
    ok = check_torch()

    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(40):
        capture.set(cv2.CAP_PROP_POS_FRAMES, total * i // 40)
        read, frame = capture.read()
        if read:
            frames.append(frame)
    capture.release()
    assert frames, f"cannot read {video}"

    results = {}
    for device in ("cuda", "cpu"):
        gpu = device == "cuda"
        detector = detection.PersonDetector(layout.models / inference.DETECTOR_MODEL.filename, gpu)
        detector.detect(frames[0])
        t = time.perf_counter()
        boxes = [detector.detect(f) for f in frames]
        det_ms = (time.perf_counter() - t) * 1000 / len(frames)
        assert detector.device == device, detector.device
        assert ("CUDAExecutionProvider" in detector.session.get_providers()) == gpu
        raw = np.concatenate([detector.session.run(
            None, {detector.input: detection.preprocess(f, detector.size)[0]})[0] for f in frames[:8]])
        del detector

        with tempfile.TemporaryDirectory() as temp:
            t = time.perf_counter()
            vocals = stems.isolate_vocals(audio, Path(temp), True, enable_gpu=gpu)
            sep_s = time.perf_counter() - t
            assert vocals is not None, "separation failed"
            used = json.loads((vocals.parent / "cache.json").read_text())["device"]
            assert used == device, f"separation fell back to {used}"
            wave = soundfile.read(str(vocals))[0].ravel()
        results[device] = (boxes, raw, wave)
        print(f"{device}: detect {det_ms:.1f} ms/frame, {sum(map(len, boxes))} people; separate {sep_s:.1f}s",
              flush=True)

    (gb, gr, gw), (cb, cr, cw) = results["cuda"], results["cpu"]
    same = sum(len(a) == len(b) for a, b in zip(gb, cb))
    det_corr, corr = correlation(gr, cr), correlation(gw, cw)
    print(f"frames with equal counts {same}/{len(frames)}; detector correlation {det_corr:.5f}; "
          f"vocals correlation {corr:.5f}", flush=True)
    ok = ok and same >= len(frames) * 0.95 and det_corr > 0.99 and corr > 0.99
    ok = check_catalog(layout.models, frames, audio) and ok

    # CTranslate2 cannot use CUDA 13, so speech recognition runs on the CPU without a warning.
    warnings = []
    recognizer = asr.Recognizer({"runtime": {"worker_threads": 4}}, {"enable_gpu": True}, lambda: None,
                                warnings.append)
    samples = asr.load_audio(audio)
    t = time.perf_counter()
    out = recognizer.transcribe(samples, "ja")
    precision = recognizer.model.model.compute_type
    text = "".join(str(s.get("text", "")) for s in out["segments"])
    print(f"recognize on {recognizer.device} {precision} {time.perf_counter() - t:.1f}s: {text}", flush=True)
    if recognizer.device != "cpu" or precision != "float32" or warnings:
        print("unexpected speech recognition setup", warnings)
        ok = False
    print("GPU CHECK OK" if ok else "GPU CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
