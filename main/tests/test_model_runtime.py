"""Shared model loading, with fake weights and fake inference engines."""
import functools
import hashlib
import http.server
import io
import json
import logging
import ssl
import subprocess
import sys
import threading
import urllib.error
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from auto_amv.core.cancellation import JobCancelled
from auto_amv.pipeline import auto_lyrics_audio, inference, torch_runtime

FILES = {"weights.onnx": b"onnx weights", "extra.json": b"{}", "weights.safetensors": b"torch weights"}


def _entry(name):
    return {"file": name, "release": "models-9", "sha256": hashlib.sha256(FILES[name]).hexdigest(),
            "size": len(FILES[name])}


CATALOG = {"demo": {"label": "示範", "license": "MIT", "install": [], "gpu_mb": 1000, "batch": 4,
                    "network": "demo:Net", "onnx": [_entry("weights.onnx")],
                    "torch": [_entry("weights.safetensors")], "shared": [_entry("extra.json")]}}


@pytest.fixture
def served(monkeypatch, tmp_path):
    root = tmp_path / "server"
    (root / "models-9").mkdir(parents=True)
    for name, data in FILES.items():
        (root / "models-9" / name).write_bytes(data)
    hits = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_request(self, *_):
            hits.append(self.path)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.delenv("AUTO_AMV_MODELS_ROOT", raising=False)
    monkeypatch.setenv("AUTO_AMV_MODEL_DOWNLOAD", "true")
    monkeypatch.setenv("AUTO_AMV_MODEL_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(inference, "_download_failures", {})
    monkeypatch.setattr(inference, "load_catalog", lambda: CATALOG)
    monkeypatch.setattr(inference, "torch_available", lambda: False)
    monkeypatch.setattr(inference, "runtime_available", lambda: True)
    models = tmp_path / "models"
    yield SimpleNamespace(root=root / "models-9", hits=hits, models=models,
                          config={"runtime": {"models_dir": str(models)}})
    server.shutdown()
    server.server_close()


def test_catalog_pins_every_file():
    catalog = inference.load_catalog()
    assert set(catalog) == {"text_detect", "text_rec", "transnet", "beat_this", "semantic", "semantic_text"}
    for name, entry in catalog.items():
        assert entry["license"] in {"MIT", "Apache-2.0"}
        for backend in ("onnx", "torch"):
            if backend not in entry:
                continue
            for spec in inference.bundle(name, backend).files:
                assert len(spec.sha256) == 64 and spec.size > 0
                assert spec.url.startswith("https://") and "/main/" not in spec.url
        if "torch" in entry:
            module = entry["network"].partition(":")[0]
            assert (inference.CATALOG.parent / "models" / f"{module}.py").is_file()
    assert "cuda" in catalog["transnet"]["install"] and "cpu" not in catalog["transnet"]["install"]
    assert catalog["semantic"]["install"] == []


def test_backend_follows_runtime(monkeypatch):
    monkeypatch.setattr(inference, "load_catalog", lambda: CATALOG)
    monkeypatch.setattr(inference, "torch_available", lambda: False)
    assert inference.bundle("demo").backend == "onnx"
    monkeypatch.setattr(inference, "torch_available", lambda: True)
    model = inference.bundle("demo")
    assert model.backend == "torch" and [f.filename for f in model.files] == ["weights.safetensors", "extra.json"]
    assert model.gpu_memory == 1000 << 20


@pytest.mark.parametrize("value,accepted", [
    ("https://mirror.example/m/", True), ("http://127.0.0.1:8000", True), ("http://mirror.example", False),
    ("file:///tmp", False), ("", False)])
def test_download_host_override(monkeypatch, value, accepted):
    monkeypatch.setenv("AUTO_AMV_MODEL_BASE_URL", value)
    assert (inference.model_base_url() != inference.MODEL_BASE_URL) is accepted
    upstream = inference.ModelSpec("a", "https://up.example/a", "0" * 64)
    assert inference.download_url(upstream) == upstream.url


def test_bundle_downloads_once_and_replaces_damage(served):
    model = inference.bundle("demo")
    paths = inference.ensure_bundle(model, served.config)
    assert [p.read_bytes() for p in paths] == [FILES["weights.onnx"], FILES["extra.json"]]
    assert len(served.hits) == 2
    assert inference.ensure_bundle(model, served.config) == paths and len(served.hits) == 2
    paths[0].write_bytes(b"x" * len(FILES["weights.onnx"]))
    inference._verified.clear()
    assert inference.ensure_bundle(model, served.config)[0].read_bytes() == FILES["weights.onnx"]
    assert len(served.hits) == 3


@pytest.mark.parametrize("payload", [None, b"wrong bytes!", b"far too many bytes for this file"])
def test_failed_download_falls_back_with_note(served, payload):
    target = served.root / "weights.onnx"
    if payload is None:
        target.unlink()
    else:
        target.write_bytes(payload)
    notes = []
    with inference.collect_notes(notes):
        assert inference.open_model("demo", served.config, fallback="基本") is None
        assert inference.open_model("demo", served.config, fallback="基本") is None
    assert notes == ["無法取得示範模型，已改用基本"]
    assert len(served.hits) == 1
    assert not list(served.models.rglob("*.part")) and not list(served.models.rglob("weights.onnx"))


def test_cancelled_download_leaves_nothing(served):
    def stop():
        raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        inference.open_model("demo", served.config, check=stop)
    assert not list(served.models.rglob("*.part")) and not inference._download_failures


@pytest.fixture
def remote(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTO_AMV_MODEL_DOWNLOAD", "true")
    monkeypatch.setattr(inference, "_download_failures", {})
    monkeypatch.setattr(inference, "DOWNLOAD_BACKOFF", (0.0, 0.0))
    data = b"0123456789" * 100

    def fetch(url, check=None):
        spec = inference.ModelSpec("w.bin", url, hashlib.sha256(data).hexdigest(), len(data))
        return inference.ensure_model(spec, [tmp_path], lambda: tmp_path, check)

    return SimpleNamespace(data=data, fetch=fetch, folder=tmp_path)


def _rejected():
    return urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate has expired"))


def test_download_prefers_bundled_certificates(remote, monkeypatch, caplog):
    used = []

    def opener(accept):
        def urlopen(request, timeout, context=None):
            kind = "system" if context is None else "bundled"
            if context is not None:
                assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
            used.append(kind)
            if kind != accept:
                raise _rejected()
            return io.BytesIO(remote.data)
        monkeypatch.setattr(inference.urllib.request, "urlopen", urlopen)
        used.clear()

    opener("bundled")
    path = remote.fetch("https://example.invalid/w")
    assert path.read_bytes() == remote.data and used == ["bundled"]
    path.unlink()

    opener("system")
    path = remote.fetch("https://example.invalid/w")
    assert path.read_bytes() == remote.data and used == ["bundled", "system"]
    path.unlink()

    opener("none")
    with caplog.at_level(logging.WARNING):
        assert remote.fetch("https://example.invalid/w") is None
    assert used == ["bundled", "system"]
    record = caplog.records[-1]
    assert "certificate has expired" in record.getMessage() and record.report is True


@pytest.fixture
def flaky(remote):
    state = SimpleNamespace(ranges=[], resume=True, fail=0)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            wanted = self.headers.get("Range")
            state.ranges.append(wanted)
            if len(state.ranges) <= state.fail:
                self.send_error(503)
                return
            start = int(wanted[6:-1]) if wanted and state.resume else 0
            body = remote.data[start:]
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(remote.data) - 1}/{len(remote.data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # The first transfer breaks off halfway.
            self.wfile.write(body[:400] if len(state.ranges) == state.fail + 1 else body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}/w"
    yield state
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("resume", [True, False])
def test_broken_download_resumes(remote, flaky, resume):
    flaky.resume, flaky.fail = resume, 1
    assert remote.fetch(flaky.url).read_bytes() == remote.data
    assert flaky.ranges == [None, None, "bytes=400-"]


def test_offline_download_gives_up_quietly(remote, flaky, caplog):
    flaky.fail = 99
    with caplog.at_level(logging.WARNING):
        assert remote.fetch(flaky.url) is None
        assert remote.fetch(flaky.url) is None
    assert len(flaky.ranges) == 3
    assert "503" in caplog.records[-1].getMessage() and not caplog.records[-1].report
    assert not list(remote.folder.iterdir())


def test_timeout_from_caller_is_not_retried(remote, flaky):
    def stop():
        raise TimeoutError("out of time")

    with pytest.raises(TimeoutError, match="out of time"):
        remote.fetch(flaky.url, stop)
    assert len(flaky.ranges) == 1 and not inference._download_failures


class Session:
    def __init__(self, fail=False, batch="n"):
        self.fail, self.batch, self.sizes = fail, batch, []

    def get_inputs(self):
        return [SimpleNamespace(name="in", shape=[self.batch, 2])]

    def run(self, _, feed):
        self.sizes.append(len(feed["in"]))
        if self.fail:
            raise RuntimeError("device lost")
        return [feed["in"] * 2]


def _bundle():
    return inference.ModelBundle("demo", "示範", "onnx", (), 1000 << 20, 4, "demo:Net")


def test_onnx_batches_and_falls_back(monkeypatch):
    sessions = {"cuda": Session(), "cpu": Session()}
    monkeypatch.setattr(inference, "create_session", lambda path, device, **_: sessions[device])
    data = np.ones((10, 2), np.float32)
    model = inference.OnnxModel(_bundle(), Path("m"), True)
    assert (model.run(data) == 2).all() and sessions["cuda"].sizes == [4, 4, 2]
    sessions["cuda"].fail = True
    notes = []
    with inference.collect_notes(notes):
        assert (model.run(data) == 2).all()
    assert model.device == "cpu" and notes == ["GPU 無法執行示範，已改用 CPU"]

    def stop():
        raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        model.run(data, stop)


def test_onnx_halves_batch_when_memory_runs_out(monkeypatch):
    class Tight(Session):
        def run(self, _, feed):
            if len(feed["in"]) > 2:
                raise RuntimeError("Available memory of 10 is smaller than requested bytes of 20")
            return super().run(_, feed)

    session = Tight()
    monkeypatch.setattr(inference, "create_session", lambda path, device, **_: session)
    model = inference.OnnxModel(_bundle(), Path("m"), True)
    data = np.arange(20, dtype=np.float32).reshape(10, 2)
    assert (model.run(data) == data * 2).all()
    assert model.device == "cuda" and session.sizes == [2] * 5


def test_unloadable_model_falls_back(served, monkeypatch):
    def broken(*_, **__):
        raise RuntimeError("bad graph")

    monkeypatch.setattr(inference, "create_session", broken)
    monkeypatch.setattr(inference, "cuda_available", lambda: False)
    notes = []
    with inference.collect_notes(notes):
        assert inference.open_model("demo", served.config) is None
    assert notes == ["示範模型無法載入，已改用基本方法"]


def test_low_host_memory_skips_large_models(served, monkeypatch, tmp_path):
    from auto_amv.core import machine

    assert machine.can_load_model("demo", "onnx") and machine.can_prefetch(1e12)
    state = {"memory": (16 * machine.GIB, 8 * machine.GIB)}
    monkeypatch.setattr(machine, "read_memory", lambda: state["memory"])
    monkeypatch.setattr(machine, "ANALYSIS_MODELS", {"demo": (2.0, 2.0)})
    monkeypatch.setattr(machine, "_guard", machine.Guard(tmp_path))
    assert machine.can_load_model("demo", "onnx")
    state["memory"] = (16 * machine.GIB, 2 * machine.GIB)
    assert machine.can_load_model("text_detect", "onnx") and not machine.can_prefetch(1e6)
    notes = []
    with inference.collect_notes(notes):
        assert inference.open_model("demo", served.config, fallback="基本") is None
    assert notes == ["可用記憶體不足，示範已改用基本"] and not served.hits


class OutOfMemoryError(RuntimeError):
    pass


@pytest.fixture
def fake_torch(monkeypatch):
    state = SimpleNamespace(free=8 * torch_runtime.GIB, limit=99, fraction=None, runs=[], error=OutOfMemoryError)

    class Tensor:
        def __init__(self, data, device="cpu"):
            self.data, self.device = data, device

        def to(self, device):
            return Tensor(self.data, device)

        def is_floating_point(self):
            return True

        def half(self):
            return self

        float = cpu = half

        def numpy(self):
            return self.data

    def network(x):
        state.runs.append((x.device, len(x.data)))
        if x.device == "cuda" and len(x.data) > state.limit:
            raise state.error("failed")
        return Tensor(x.data + 1)

    cuda = SimpleNamespace(
        is_available=lambda: True, mem_get_info=lambda: (state.free, 8 * torch_runtime.GIB),
        memory_reserved=lambda: 0, memory_allocated=lambda: 0, empty_cache=lambda: None,
        set_per_process_memory_fraction=lambda f: setattr(state, "fraction", f))
    torch = SimpleNamespace(cuda=cuda, inference_mode=nullcontext, from_numpy=Tensor)
    monkeypatch.setattr(torch_runtime, "load_torch", lambda: torch)
    monkeypatch.setattr(torch_runtime, "build", lambda *a: network)
    monkeypatch.setattr(inference, "cuda_free_memory", lambda: state.free)
    return state


def test_torch_halves_batch_then_moves_to_cpu(fake_torch):
    data = np.zeros((8, 2), np.float32)
    model = torch_runtime.TorchModel(_bundle(), Path("m"), True)
    assert model.device == "cuda" and model.batch == 4 and fake_torch.fraction == 0.8
    fake_torch.limit = 2
    notes = []
    with inference.collect_notes(notes):
        assert (model.run(data) == 1).all()
        assert model.batch == 2 and not notes
        fake_torch.limit = 0
        assert (model.run(data) == 1).all()
    assert model.device == "cpu" and notes == ["GPU 記憶體不足，示範已改用 CPU"]


def test_torch_respects_free_memory_and_other_errors(fake_torch):
    assert torch_runtime.batch_for(8, 1000, 500) == 4 and torch_runtime.batch_for(8, 1000, 0) == 1
    model = torch_runtime.TorchModel(_bundle(), Path("m"), True)
    fake_torch.limit, fake_torch.error = 0, RuntimeError
    model.run(np.zeros((4, 2), np.float32))
    assert fake_torch.runs[:2] == [("cuda", 4), ("cpu", 1)]
    fake_torch.free = 600 << 20
    notes = []
    with inference.collect_notes(notes):
        assert torch_runtime.TorchModel(_bundle(), Path("m"), True).device == "cpu"
    assert len(notes) == 1


def test_torch_caches_stay_inside_app_folder(monkeypatch, tmp_path):
    names = ("TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
             "TORCH_EXTENSIONS_DIR", "HF_HUB_DISABLE_TELEMETRY", "TORCH_CPP_LOG_LEVEL")
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    torch_runtime.isolate_caches()
    import os
    assert all(Path(os.environ[n]).is_relative_to(tmp_path) for n in names[:5])


def test_packaged_torch_ignores_host_cuda(monkeypatch, tmp_path):
    (tmp_path / "version.py").write_text("cuda: Optional[str] = '14.1'\n", encoding="utf-8")
    env = {"CUDA_PATH_V14_1": "host"}
    monkeypatch.setattr(torch_runtime, "os", SimpleNamespace(environ=env))
    monkeypatch.setattr(torch_runtime, "sys", SimpleNamespace(platform="win32"))
    spec = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(torch_runtime, "importlib", SimpleNamespace(util=SimpleNamespace(find_spec=lambda _: spec)))

    monkeypatch.setattr(torch_runtime, "bundled_models_dir", lambda: None)
    torch_runtime.ignore_host_cuda()
    assert env == {"CUDA_PATH_V14_1": "host"}

    monkeypatch.setattr(torch_runtime, "bundled_models_dir", lambda: tmp_path)
    torch_runtime.ignore_host_cuda()
    assert set(env) == {"CUDA_PATH_V14_1", "NVTOOLSEXT_PATH"}
    assert all(Path(v).is_relative_to(tmp_path) and not Path(v).exists() for v in env.values())


def test_onnx_telemetry_is_off_before_import(monkeypatch):
    import builtins
    import os

    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    seen = []
    real = builtins.__import__

    def spy(name, *args, **kwargs):
        if name == "onnxruntime":
            seen.append(os.environ.get("ORT_DISABLE_TELEMETRY"))
            return SimpleNamespace(set_default_logger_severity=lambda _: None)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", spy)
    inference._ort()
    monkeypatch.undo()
    assert seen == ["1"]


def test_pipeline_import_does_not_load_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import auto_amv.pipeline.runner, auto_amv.pipeline.mcp_tools; print('torch' in sys.modules)")
    source = str(Path(inference.__file__).resolve().parents[2])
    out = subprocess.run([sys.executable, "-B", "-c", code, source], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_cuda_13_runtime_recognizes_speech_on_cpu(monkeypatch, tmp_path):
    calls = []
    fake = SimpleNamespace(WhisperModel=lambda path, **kw: calls.append(kw) or object())
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", SimpleNamespace(download_model=None))
    monkeypatch.setattr(auto_lyrics_audio, "_ensure_whisper_importable", lambda: None)
    monkeypatch.setattr(auto_lyrics_audio, "resolve_model", lambda *_: ("base", tmp_path))
    monkeypatch.setattr(auto_lyrics_audio, "_models", {})
    monkeypatch.setattr(inference, "cuda_major", lambda: 13)
    monkeypatch.setattr(inference, "preload_cuda", lambda: pytest.fail("must not try CUDA"))
    warnings = []
    recognizer = auto_lyrics_audio.Recognizer({}, {"enable_gpu": True}, lambda: None, warnings.append)
    recognizer._ensure()
    assert (calls[0]["device"], calls[0]["compute_type"]) == ("cpu", "float32") and not warnings


def test_damaged_optional_model_is_reported(monkeypatch, tmp_path):
    from auto_amv.desktop import preflight

    monkeypatch.setattr(inference, "load_catalog", lambda: json.loads(json.dumps(CATALOG)))
    monkeypatch.setattr(inference, "torch_available", lambda: False)
    assert not [p for p in preflight.check_models(tmp_path) if "weights" in p]
    (tmp_path / "weights.onnx").write_bytes(b"bad")
    assert "模型 weights.onnx 已損毀" in preflight.check_models(tmp_path)
    assert (tmp_path / "weights.onnx.broken").exists()
