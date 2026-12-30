"""Convert the Beat This! final0 checkpoint and compare with the upstream implementation."""
import numpy as np

from common import arguments, export_onnx, fetch, report, run_onnx, save_weights


def sample_audio(seconds: int = 40) -> np.ndarray:
    """A synthetic 120 BPM groove with an accented first beat."""
    sr = 22050
    rng = np.random.default_rng(3)
    t = np.arange(seconds * sr) / sr
    audio = 0.05 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 330 * t)
    hit = np.arange(int(0.15 * sr)) / sr
    kick = np.sin(2 * np.pi * (60 + 80 * np.exp(-hit * 30)) * hit) * np.exp(-hit * 25)
    snare = rng.standard_normal(len(hit)) * np.exp(-hit * 30)
    for i in range(seconds * 2):
        at = int(i * sr / 2)
        audio[at:at + len(hit)] += (0.8 if i % 4 == 0 else 0.4) * kick if i % 2 == 0 else 0.4 * snare
    return audio.astype(np.float32)


class _Runner:
    def __init__(self, fn):
        self.run = lambda x, check=None: fn(x)


def main() -> None:
    args = arguments(__doc__)
    import torch
    from beat_this.inference import Audio2Beats

    from auto_amv.pipeline import beats
    from auto_amv.pipeline.models.beat_this import BeatThis

    fetch(args.work, "beat_this", "LICENSE")
    path = fetch(args.work, "beat_this", "final0.ckpt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("model."): v for k, v in checkpoint["state_dict"].items()}
    network = BeatThis().eval()
    wanted = network.state_dict()
    dropped = sorted(set(state) - set(wanted))
    if any("rotary_embed" not in k for k in dropped):
        raise SystemExit(f"unexpected weights: {dropped}")
    network.load_state_dict({k: state[k] for k in wanted})
    save_weights(network.state_dict(), args.out / "beat_this_final0.safetensors")

    upstream = Audio2Beats(checkpoint_path=str(path), device="cpu")
    audio = sample_audio()
    spec = beats.spectrogram(audio, beats.SAMPLE_RATE)
    expected_spec = upstream.signal2spect(audio, beats.SAMPLE_RATE)
    expected = np.stack([x.numpy() for x in upstream.spect2frames(expected_spec)], -1)

    def forward(x):
        with torch.inference_mode():
            return network(torch.from_numpy(x)).numpy()

    onnx_path = args.out / "beat_this_final0.onnx"
    export_onnx(network, torch.from_numpy(np.stack([spec[:600], spec[100:700]])), onnx_path, dynamic={1: "time"})
    ours = beats.predict(_Runner(forward), spec)
    exported = beats.predict(_Runner(lambda x: run_onnx(onnx_path, x)), spec)
    short = spec[None, :333]
    found, _ = beats.decode(ours)
    reference, _ = upstream(audio, beats.SAMPLE_RATE)
    report(args.work, "beat_this", {
        "spectrogram_max_diff": (np.abs(spec - expected_spec.numpy()).max(), 0.02),
        "torch_vs_upstream_max_logit_diff": (np.abs(ours - expected).max(), 0.1),
        "onnx_vs_torch_max_logit_diff": (np.abs(exported - ours).max(), 0.05),
        "onnx_short_input_max_logit_diff": (np.abs(run_onnx(onnx_path, short) - forward(short)).max(), 0.05),
        "beat_count_diff": (abs(len(found) - len(reference)), 1),
        "missing_beats": (max(0, 40 - len(found)), 0),
    })


if __name__ == "__main__":
    main()
