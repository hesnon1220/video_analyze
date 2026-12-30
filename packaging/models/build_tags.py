"""Precompute the tag vectors shipped with the application."""
import json

import numpy as np

from common import PIPELINE
from tags import BIAS, TAGS, TEMPLATE


def build(encode, target=PIPELINE / "semantic_tags.npz") -> None:
    """`encode` maps a list of texts to unit vectors."""
    entries, vectors = [], []
    for group, rows in TAGS.items():
        for label, value, prompts in rows:
            mean = np.asarray(encode([TEMPLATE.format(p) for p in prompts]), np.float32).mean(0)
            vectors.append(mean / np.linalg.norm(mean))
            entry = {"group": group, "label": label, "value": value}
            if BIAS.get(label):
                entry["bias"] = BIAS[label]
            entries.append(entry)
    np.savez_compressed(target, vectors=np.stack(vectors).astype(np.float16),
                        entries=np.array(json.dumps(entries, ensure_ascii=False)))


if __name__ == "__main__":
    from common import arguments

    args = arguments(__doc__)
    import torch

    from auto_amv.pipeline import semantic, torch_runtime

    tokenizer = semantic.Tokenizer(args.out / "siglip2_tokenizer.json")
    network = torch_runtime.build("siglip:TextEncoder", args.out / "siglip2_text.safetensors")
    with torch.inference_mode():
        build(lambda texts: network(torch.from_numpy(tokenizer(texts))).numpy())
