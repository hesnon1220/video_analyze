"""Shared helpers for converting upstream weights into the files published as models-N.

These scripts run only in a developer environment. Nothing here ships to users.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PIPELINE = ROOT / "main" / "src" / "auto_amv" / "pipeline"
RELEASE = "models-1"
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / "main" / "src"))


def arguments(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--work", type=Path, required=True, help="folder for downloads and intermediate files")
    parser.add_argument("--out", type=Path, required=True, help="folder that receives the converted files")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(work: Path, model: str, name: str) -> Path:
    """Download one pinned upstream file and verify it."""
    source = SOURCES[model]
    entry = source["files"][name]
    path = work / "upstream" / model / name
    if path.is_file() and sha256(path) == entry["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = entry.get("url") or source["base"] + name
    print("download", url, flush=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "auto-amv-build"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    if sha256(partial) != entry["sha256"]:
        partial.unlink()
        raise SystemExit(f"checksum mismatch for {url}")
    os.replace(partial, path)
    return path


def save_weights(weights: dict, path: Path, half: bool = False) -> None:
    import torch
    from safetensors.torch import save_file

    dtype = torch.float16 if half else torch.float32
    clean = {k: (v.to(dtype) if v.is_floating_point() else v).contiguous().clone() for k, v in sorted(weights.items())}
    save_file(clean, str(path))


def export_onnx(network, sample, path: Path, dynamic: dict | None = None, half_storage: bool = False) -> None:
    """Export with a dynamic batch. `dynamic` maps extra input axes to names."""
    import onnx
    import torch

    axes = {0: "batch", **(dynamic or {})}
    raw = path.with_suffix(".raw.onnx")
    with torch.no_grad():
        torch.onnx.export(network.eval(), (sample,), str(raw), input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": axes, "output": axes}, opset_version=17, dynamo=False,
                          do_constant_folding=True)
    model = onnx.load(str(raw))
    if half_storage:
        store_half(model)
    model.graph.doc_string = ""
    model.doc_string = ""
    for node in model.graph.node:
        node.doc_string = ""
    onnx.save(model, str(path))
    raw.unlink()
    for leftover in raw.parent.glob(raw.name + "*"):
        leftover.unlink()


def store_half(model) -> None:
    """Keep large weights in FP16 on disk while computing in FP32, which is faster on CPUs."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    casts = []
    for index, tensor in enumerate(list(model.graph.initializer)):
        if tensor.data_type != onnx.TensorProto.FLOAT or np.prod(tensor.dims) < 4096:
            continue
        name = tensor.name
        half = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), name + "_fp16")
        model.graph.initializer[index].CopyFrom(half)
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=onnx.TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def run_onnx(path: Path, sample):
    import onnxruntime

    onnxruntime.set_default_logger_severity(3)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"input": sample})[0]


def report(work: Path, model: str, checks: dict) -> None:
    """Record comparison results. Each check is (measured, limit) and passes when measured <= limit."""
    from importlib import metadata

    versions = {}
    for name in ("torch", "onnx", "onnxruntime", "onnxruntime-gpu", "transformers", "safetensors", "beat-this",
                 "tokenizers", "numpy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    failed = [k for k, (value, limit) in checks.items() if not value <= limit]
    data = {"tools": versions, "checks": {k: {"value": float(v), "limit": l} for k, (v, l) in checks.items()}}
    (work / f"report-{model}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    for key, (value, limit) in checks.items():
        print(f"{model}: {key} = {value:.6f} (limit {limit})", flush=True)
    if failed:
        raise SystemExit(f"{model}: failed checks {failed}")
