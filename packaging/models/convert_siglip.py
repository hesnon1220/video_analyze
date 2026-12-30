"""Split SigLIP 2 into FP16 image and text encoders and precompute the tag vectors."""
import shutil

import numpy as np

from build_tags import build as build_tags
from common import SOURCES, arguments, export_onnx, fetch, report, run_onnx, save_weights


def encoder(src: dict, prefix: str, final: str) -> dict:
    import torch

    out = {}
    for kind in ("weight", "bias"):
        out[f"encoder.norm.{kind}"] = src[f"{prefix}.{final}.{kind}"]
        for i in range(12):
            a, b = f"{prefix}.encoder.layers.{i}", f"encoder.layers.{i}"
            out[f"{b}.norm1.{kind}"] = src[f"{a}.layer_norm1.{kind}"]
            out[f"{b}.norm2.{kind}"] = src[f"{a}.layer_norm2.{kind}"]
            out[f"{b}.qkv.{kind}"] = torch.cat([src[f"{a}.self_attn.{p}_proj.{kind}"] for p in "qkv"])
            out[f"{b}.proj.{kind}"] = src[f"{a}.self_attn.out_proj.{kind}"]
            for fc in ("fc1", "fc2"):
                out[f"{b}.{fc}.{kind}"] = src[f"{a}.mlp.{fc}.{kind}"]
    return out


def vision_weights(src: dict) -> dict:
    p, h = "vision_model", "vision_model.head"
    out = encoder(src, p, "post_layernorm")
    w, b = src[f"{h}.attention.in_proj_weight"], src[f"{h}.attention.in_proj_bias"]
    out["query"] = src[f"{h}.probe"] @ w[:768].T + b[:768]
    out["kv.weight"], out["kv.bias"] = w[768:], b[768:]
    out["position"] = src[f"{p}.embeddings.position_embedding.weight"][None]
    for kind in ("weight", "bias"):
        out[f"patch.{kind}"] = src[f"{p}.embeddings.patch_embedding.{kind}"]
        out[f"proj.{kind}"] = src[f"{h}.attention.out_proj.{kind}"]
        out[f"norm.{kind}"] = src[f"{h}.layernorm.{kind}"]
        for fc in ("fc1", "fc2"):
            out[f"{fc}.{kind}"] = src[f"{h}.mlp.{fc}.{kind}"]
    return out


def text_weights(src: dict) -> dict:
    p = "text_model"
    out = encoder(src, p, "final_layer_norm")
    out["tokens.weight"] = src[f"{p}.embeddings.token_embedding.weight"]
    out["position"] = src[f"{p}.embeddings.position_embedding.weight"][None]
    for kind in ("weight", "bias"):
        out[f"head.{kind}"] = src[f"{p}.head.{kind}"]
    return out


def sample_images() -> np.ndarray:
    from PIL import Image, ImageDraw

    images = []
    for i, color in enumerate([(90, 160, 230), (20, 20, 50), (230, 120, 60)]):
        image = Image.new("RGB", (640, 360), color)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 240, 640, 360), fill=(40, 120 + i * 30, 60))
        draw.ellipse((400, 50, 500, 150), fill=(250, 240, 200))
        draw.polygon([(100, 240), (200, 100), (300, 240)], fill=(120, 80, 60))
        images.append(image)
    return images


def pooled(output):
    import torch

    value = output if isinstance(output, torch.Tensor) else output.pooler_output
    return torch.nn.functional.normalize(value.float(), dim=-1).numpy()


def gap(a, b) -> float:
    return float(1.0 - (a * b).sum(-1).min())


def main() -> None:
    args = arguments(__doc__)
    import torch
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    from auto_amv.pipeline import semantic
    from auto_amv.pipeline.models.siglip import TextEncoder, VisionEncoder

    for name in SOURCES["siglip2"]["files"]:
        fetch(args.work, "siglip2", name)
    folder = args.work / "upstream" / "siglip2"
    src = load_file(str(folder / "model.safetensors"))
    vision, text = VisionEncoder().eval(), TextEncoder().eval()
    vision.load_state_dict(vision_weights(src))
    text.load_state_dict(text_weights(src))
    del src

    images = sample_images()
    lines = ["Running under the blue sky", "君の手を握って走り出す", "在海邊看著夕陽", "la la " * 60]
    tokenizer = semantic.Tokenizer(folder / "tokenizer.json")
    ids = tokenizer(lines)
    pixels = semantic.to_input(np.stack([semantic.pixels(np.asarray(i)[..., ::-1]) for i in images]))

    reference = AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                          dtype=torch.float32).eval()
    ref_tokens = AutoTokenizer.from_pretrained(folder, local_files_only=True)(
        [" ".join(t.lower().split()) for t in lines], padding="max_length", max_length=64, truncation=True,
        return_tensors="pt")["input_ids"]
    ref_pixels = AutoImageProcessor.from_pretrained(folder, local_files_only=True)(
        images=images, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        ref_v = pooled(reference.get_image_features(pixel_values=ref_pixels))
        ref_t = pooled(reference.get_text_features(input_ids=ref_tokens))
        full_v = vision(ref_pixels).numpy()
        full_t = text(ref_tokens).numpy()
    del reference

    # Both formats carry the same FP16-rounded weights.
    for network in (vision, text):
        network.half().float()
    save_weights(vision.state_dict(), args.out / "siglip2_vision.safetensors", half=True)
    save_weights(text.state_dict(), args.out / "siglip2_text.safetensors", half=True)
    shutil.copyfile(folder / "tokenizer.json", args.out / "siglip2_tokenizer.json")
    export_onnx(vision, torch.from_numpy(pixels[:2].copy()), args.out / "siglip2_vision.onnx", half_storage=True)
    export_onnx(text, torch.from_numpy(ids[:2].copy()), args.out / "siglip2_text.onnx", half_storage=True)

    with torch.inference_mode():
        ours_v, ours_t = vision(torch.from_numpy(pixels)).numpy(), text(torch.from_numpy(ids)).numpy()
        build_tags(lambda texts: text(torch.from_numpy(tokenizer(texts))).numpy())

    report(args.work, "siglip2", {
        "tokenizer_mismatches": (int((ids != ref_tokens.numpy()).sum()), 0),
        "vision_fp32_cosine_gap": (gap(full_v, ref_v), 1e-4),
        "text_fp32_cosine_gap": (gap(full_t, ref_t), 1e-4),
        "vision_fp16_and_preprocessing_cosine_gap": (gap(ours_v, ref_v), 0.01),
        "text_fp16_cosine_gap": (gap(ours_t, ref_t), 0.002),
        "vision_onnx_cosine_gap": (gap(run_onnx(args.out / "siglip2_vision.onnx", pixels), ours_v), 1e-3),
        "text_onnx_cosine_gap": (gap(run_onnx(args.out / "siglip2_text.onnx", ids), ours_t), 1e-3),
    })


if __name__ == "__main__":
    main()
