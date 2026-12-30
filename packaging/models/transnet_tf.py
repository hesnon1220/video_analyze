"""Step 1 for TransNetV2, run in an environment with TensorFlow.

Extracts the weights under the names used by the official PyTorch port and records reference outputs.
The name mapping follows inference-pytorch/convert_weights.py of soCzech/TransNetV2 (MIT).
"""
import os

import numpy as np

from common import SOURCES, arguments, fetch

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
NAMES = {"conv_spatial": "layers.0", "conv_temporal": "layers.1", "kernel:0": "weight", "gamma:0": "weight",
         "bias:0": "bias", "beta:0": "bias", "dense": "fc1", "dense_1": "cls_layer1", "dense_2": "cls_layer2",
         "dense_3": "frame_sim_layer.projection", "dense_4": "frame_sim_layer.fc",
         "dense_5": "color_hist_layer.fc", "FrameSimilarity": "", "ColorHistograms": "",
         "moving_mean:0": "running_mean", "moving_variance:0": "running_var"}


def rename(name: str) -> str:
    parts = []
    for part in name.replace("TransNet/", "").split("/"):
        if part.startswith(("SDDCNN", "DDCNN")):
            head, number = part.split("_")
            part = f"{head}.{int(number) - 1}"
        parts.append(NAMES.get(part, part))
    return ".".join(p for p in parts if p)


def convert(value: np.ndarray) -> np.ndarray:
    if value.ndim == 5:
        return value.transpose(4, 3, 0, 1, 2)
    return value.T if value.ndim == 2 else value


def samples() -> np.ndarray:
    """Clips with hard cuts and a dissolve, so that the outputs are not all near zero."""
    rng = np.random.default_rng(7)

    def shot(length):
        base = rng.integers(0, 256, (3, 6, 3)).astype(np.float32).repeat(9, 0).repeat(8, 1)
        return np.stack([np.roll(base, i // 4, axis=1) for i in range(length)])

    a, b, c = shot(40), shot(30), shot(30)
    mix = np.linspace(0, 1, 20)[:, None, None, None]
    d, e = shot(100), shot(100)
    fade = np.concatenate([d[:40], d[40:60] * (1 - mix) + e[40:60] * mix, e[60:]])
    noise = rng.integers(0, 256, (100, 27, 48, 3))
    return np.stack([np.concatenate([a, b, c]), fade, noise]).astype(np.uint8)


def main() -> None:
    args = arguments(__doc__)
    import tensorflow as tf

    for name in SOURCES["transnetv2"]["files"]:
        fetch(args.work, "transnetv2", name)
    model = tf.saved_model.load(str(args.work / "upstream" / "transnetv2"))
    np.savez(args.work / "transnet_weights.npz", **{rename(v.name): convert(v.numpy()) for v in model.variables})
    frames = samples()
    single, many = model(tf.cast(frames, tf.float32))
    expected = np.concatenate([tf.sigmoid(single).numpy(), tf.sigmoid(many["many_hot"]).numpy()], -1)
    np.savez(args.work / "transnet_reference.npz", frames=frames, expected=expected, version=tf.__version__)
    print("peak probabilities", expected.max(axis=1))


if __name__ == "__main__":
    main()
