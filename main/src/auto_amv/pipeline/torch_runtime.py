"""PyTorch backend of the shared inference interface. Only the GPU runtime ships PyTorch."""
from __future__ import annotations

import gc
import importlib.util
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from auto_amv.core.portable import bundled_models_dir
from auto_amv.pipeline import inference

logger = logging.getLogger(__name__)
GIB = 1024 ** 3
# Left free for the desktop and for ONNX Runtime sessions in this process.
RESERVE = GIB // 2
MAX_FRACTION = 0.8


def isolate_caches() -> None:
    """Keep PyTorch and CUDA caches inside the application's own folder."""
    cache = os.environ.get("XDG_CACHE_HOME")
    home = os.environ.get("TORCH_HOME")
    folder = Path(home) if home else (Path(cache) if cache else Path(tempfile.gettempdir())) / "torch"
    os.environ["TORCH_HOME"] = str(folder)
    for name, leaf in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                       ("CUDA_CACHE_PATH", "cuda"), ("TORCH_EXTENSIONS_DIR", "extensions")):
        os.environ.setdefault(name, str(folder / leaf))
    # Weights are only read from verified local files. HF_HUB_OFFLINE stays unset because
    # faster-whisper shares the process and may still need to fetch its own model.
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")


def ignore_host_cuda() -> None:
    """Stop PyTorch on Windows from searching a CUDA toolkit installed on the host."""
    if sys.platform != "win32" or bundled_models_dir() is None:
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return
    root = Path(spec.origin).parent
    # PyTorch skips folders that do not exist. The bundled libraries are loaded separately.
    absent = str(root / "no-host-cuda")
    os.environ["NVTOOLSEXT_PATH"] = absent
    try:
        found = re.search(r"^cuda\b.*=\s*['\"]([0-9.]+)['\"]", (root / "version.py").read_text("utf-8"), re.M)
    except OSError:
        found = None
    os.environ["CUDA_PATH_V" + (found.group(1) if found else "13.2").replace(".", "_")] = absent


def load_torch():
    isolate_caches()
    ignore_host_cuda()
    import torch

    torch.set_num_threads(max(1, inference.default_threads()))
    return torch


def is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in text or "alloc_failed" in text


def batch_for(limit: int, needed: int, free: Optional[int]) -> int:
    """Scale the batch down when less memory is free than the full batch needs."""
    if free is None or needed <= 0 or free >= needed:
        return max(1, limit)
    return max(1, int(limit * max(free, 0) / needed))


def _limit_memory(torch) -> None:
    free, total = torch.cuda.mem_get_info()
    measured = inference.cuda_free_memory()
    if measured is not None:
        free = min(free, measured)
    usable = free + torch.cuda.memory_reserved() - RESERVE
    torch.cuda.set_per_process_memory_fraction(max(0.05, min(MAX_FRACTION, usable / total)))


def _free(torch) -> Optional[int]:
    free = inference.cuda_free_memory()
    if free is None:
        free = torch.cuda.mem_get_info()[0]
    return free + max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())


def build(reference: str, path: Path, device: str = "cpu", half: bool = False):
    torch = load_torch()
    from safetensors.torch import load_file

    with torch.device("meta"):
        network = inference.load_network(reference)()
    weights = load_file(str(path), device=device)
    dtype = torch.float16 if half else torch.float32
    weights = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in weights.items()}
    network.load_state_dict(weights, assign=True)
    return network.eval()


class TorchModel:
    backend = "torch"

    def __init__(self, model: inference.ModelBundle, path: Path, use_gpu: bool):
        self.model, self.path = model, Path(path)
        self.torch = load_torch()
        self.device, self.network, self.batch = "cpu", None, 1
        if use_gpu:
            with inference.GPU_LOCK:
                try:
                    if not self.torch.cuda.is_available():
                        raise RuntimeError("CUDA is unavailable")
                    free = _free(self.torch)
                    if free is not None and free < model.gpu_memory // 2 + RESERVE:
                        raise MemoryError("not enough free GPU memory")
                    _limit_memory(self.torch)
                    self.network = build(model.network, self.path, "cuda", model.half)
                    self.device = "cuda"
                    self.batch = batch_for(model.batch, model.gpu_memory, None if free is None else free - RESERVE)
                except Exception as exc:
                    logger.warning("%s could not start on GPU (%s: %s)", model.name, type(exc).__name__, exc)
                    self._release()
                    inference.note(f"GPU 記憶體不足或無法使用，{model.label}已改用 CPU")
        if self.network is None:
            self.network = build(model.network, self.path, "cpu")

    def _release(self) -> None:
        self.network = None
        gc.collect()
        try:
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        except Exception:
            pass

    def _to_cpu(self, reason: str) -> None:
        self._release()
        self.device, self.batch = "cpu", 1
        inference.note(f"{reason}，{self.model.label}已改用 CPU")
        self.network = build(self.model.network, self.path, "cpu")

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
            if self.device == "cuda" and self.model.half and x.is_floating_point():
                x = x.half()
            return self.network(x).float().cpu().numpy()

    def run(self, inputs: np.ndarray, check: Optional[Callable[[], None]] = None) -> np.ndarray:
        outputs, at = [], 0
        while at < len(inputs):
            if check:
                check()
            step = self.batch
            if self.device != "cuda":
                outputs.append(self._forward(inputs[at:at + step]))
                at += step
                continue
            with inference.GPU_LOCK:
                failure = None
                try:
                    outputs.append(self._forward(inputs[at:at + step]))
                    at += step
                except Exception as exc:
                    # Handled outside the block so the traceback no longer holds GPU tensors.
                    failure = (is_oom(exc), f"{type(exc).__name__}: {exc}")
                if failure:
                    oom, detail = failure
                    logger.warning("%s failed on GPU with batch %d (%s)", self.model.name, step, detail[:200])
                    if oom and step > 1:
                        gc.collect()
                        self.torch.cuda.empty_cache()
                        self.batch = max(1, min(step, len(inputs) - at) // 2)
                    else:
                        self._to_cpu("GPU 記憶體不足" if oom else "GPU 執行失敗")
        return np.concatenate(outputs) if len(outputs) > 1 else outputs[0]

    def close(self) -> None:
        if self.device == "cuda":
            with inference.GPU_LOCK:
                self._release()
        self.network = None


def selftest() -> None:
    """Exercise convolutions and matrix products on the GPU."""
    torch = load_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use CUDA")
    with torch.inference_mode():
        x = torch.ones(64, 64, device="cuda")
        conv = torch.nn.functional.conv2d(x.view(1, 1, 64, 64), torch.ones(1, 1, 3, 3, device="cuda"))
        total = float((x @ x).sum().item()) + float(conv.sum().item())
    if abs(total - (64 ** 3 + 62 * 62 * 9)) > 1:
        raise RuntimeError("invalid PyTorch GPU output")
