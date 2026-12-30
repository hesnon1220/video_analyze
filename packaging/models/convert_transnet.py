"""Step 2 for TransNetV2: write safetensors and ONNX, then compare both with TensorFlow."""
import json

import numpy as np

from common import arguments, export_onnx, report, run_onnx, save_weights


def main() -> None:
    args = arguments(__doc__)
    import torch

    from auto_amv.pipeline.models.transnetv2 import TransNetV2

    network = TransNetV2().eval()
    weights = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in np.load(args.work / "transnet_weights.npz").items()}
    for key in network.state_dict():
        if key.endswith("num_batches_tracked"):
            weights[key] = torch.tensor(0)
    network.load_state_dict(weights)
    reference = np.load(args.work / "transnet_reference.npz")
    frames, expected = reference["frames"], reference["expected"]
    save_weights(network.state_dict(), args.out / "transnetv2.safetensors")
    onnx_path = args.out / "transnetv2.onnx"
    export_onnx(network, torch.from_numpy(frames[:2].copy()), onnx_path)
    with torch.inference_mode():
        ours = network(torch.from_numpy(frames)).numpy()
    exported = run_onnx(onnx_path, frames)
    report(args.work, "transnetv2", {
        "torch_vs_tensorflow_max_diff": (np.abs(ours - expected).max(), 0.01),
        "onnx_vs_torch_max_diff": (np.abs(exported - ours).max(), 0.01),
        "onnx_single_batch_max_diff": (np.abs(run_onnx(onnx_path, frames[:1]) - ours[:1]).max(), 0.01),
    })
    path = args.work / "report-transnetv2.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tools"]["tensorflow"] = str(reference["version"])
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
