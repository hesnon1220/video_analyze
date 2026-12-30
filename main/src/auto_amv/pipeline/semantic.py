"""Shot descriptions and lyric vectors from SigLIP 2."""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from auto_amv.core.cancellation import check_cancelled
from auto_amv.pipeline import inference

logger = logging.getLogger(__name__)
MODEL_ID = "siglip2-b16-224"
SIZE, LENGTH = 224, 64
TAG_FILE = Path(__file__).with_name("semantic_tags.npz")
# Calibrated similarity below which an optional label is not shown.
MIN_SCORE = {"place": 0.055, "action": 0.082, "feeling": 0.095}
MAX_TAGS = {"place": 2, "action": 1, "feeling": 1}
# Below this lead over the runner-up, the mood measured from the pixels is kept.
MOOD_MARGIN = 0.008
_tags: Optional["TagTable"] = None
_lock = threading.Lock()


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def pixels(frame: np.ndarray) -> np.ndarray:
    """BGR frame -> RGB uint8 [224, 224, 3], squashed like the reference processor."""
    image = Image.fromarray(np.ascontiguousarray(frame[..., ::-1]))
    return np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR))


def to_input(images: np.ndarray) -> np.ndarray:
    return (images.astype(np.float32) / 127.5 - 1.0).transpose(0, 3, 1, 2)


class Tokenizer:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer as Backend

        self.backend = Backend.from_str(Path(path).read_text(encoding="utf-8"))
        self.backend.enable_truncation(LENGTH)
        self.backend.enable_padding(length=LENGTH, pad_id=0, pad_token="<pad>")

    def __call__(self, texts: list[str]) -> np.ndarray:
        cleaned = [" ".join(str(t).lower().split()) for t in texts]
        return np.asarray([e.ids for e in self.backend.encode_batch(cleaned)], np.int64).reshape(-1, LENGTH)


def clean_lyric(text: str) -> str:
    text = re.sub(r"\{[^}]*\}|\[[^\]]*\]", " ", str(text or ""))
    return " ".join(text.replace("\\N", " ").split())


class TagTable:
    def __init__(self, path: Path = TAG_FILE):
        with np.load(path, allow_pickle=False) as data:
            self.vectors = normalize(data["vectors"])
            self.entries = json.loads(str(data["entries"]))
        self.bias = np.array([float(e.get("bias") or 0.0) for e in self.entries], np.float32)
        self.groups: dict[str, np.ndarray] = {}
        for group in dict.fromkeys(e["group"] for e in self.entries):
            self.groups[group] = np.array([i for i, e in enumerate(self.entries) if e["group"] == group])

    def scores(self, vector: np.ndarray) -> np.ndarray:
        return self.vectors @ normalize(vector) + self.bias

    def best(self, scores: np.ndarray, group: str) -> dict[str, str]:
        members = self.groups[group]
        return self.entries[members[int(scores[members].argmax())]]

    def ranked(self, scores: np.ndarray, group: str) -> list[str]:
        members = self.groups[group]
        order = members[np.argsort(-scores[members])][:MAX_TAGS[group]]
        top = float(scores[order[0]])
        return [self.entries[i]["label"] for i in order
                if scores[i] >= MIN_SCORE[group] and scores[i] >= top - 0.015]

    def presence(self, scores: np.ndarray) -> float:
        """How clearly the shot shows people, from 0 to 1."""
        members = self.groups["people"]
        empty = [i for i in members if self.entries[i]["value"] == "none"]
        filled = [i for i in members if self.entries[i]["value"] != "none"]
        gap = float(scores[filled].max() - scores[empty].max())
        return float(1.0 / (1.0 + np.exp(-gap * 60.0)))


def tag_table() -> TagTable:
    global _tags
    with _lock:
        if _tags is None:
            _tags = TagTable()
        return _tags


def describe(vector: np.ndarray, base: dict[str, Any], table: Optional[TagTable] = None) -> dict[str, Any]:
    """Replace the heuristic scale, mood and caption. Motion stays measured from the frames."""
    table = table or tag_table()
    scores = table.scores(vector)
    scale, people, mood = (table.best(scores, g) for g in ("scale", "people", "mood"))
    presence = table.presence(scores)
    motion = float(base.get("motion") or 0.0)
    tags = [scale["label"]]
    if people["value"] != "none":
        tags.append(people["label"])
    tags += table.ranked(scores, "place")
    if presence >= 0.3:
        tags += table.ranked(scores, "action")
        tags += table.ranked(scores, "feeling")
    chosen = mood["value"]
    # The heuristic still knows what the pixels say: unclear moods and very fast shots keep that reading.
    measured = base.get("mood")
    if measured in ("dark", "vivid", "tense", "calm") and _margin(scores, table, "mood") < MOOD_MARGIN:
        chosen = measured
    if motion > 0.12 and chosen == "calm":
        chosen = "tense"
    caption = "、".join(tags) + ("，動作大" if motion > 0.08 else "，動作小")
    return {**base, "shot_scale": scale["value"], "mood": chosen, "tags": tags, "caption": caption,
            "caption_source": "siglip", "presence": round(presence, 3)}


def _margin(scores: np.ndarray, table: TagTable, group: str) -> float:
    values = np.sort(scores[table.groups[group]])
    return float(values[-1] - values[-2])


def encode_images(model, images: list[np.ndarray]) -> np.ndarray:
    if not images:
        return np.zeros((0, 768), np.float32)
    out = []
    for at in range(0, len(images), 64):
        out.append(model.run(to_input(np.stack(images[at:at + 64])), check_cancelled))
    return normalize(np.concatenate(out))


def encode_texts(texts: list[str], config: Optional[dict[str, Any]]) -> Optional[np.ndarray]:
    """Vectors for lyric lines, or None when the text encoder is unavailable."""
    model = inference.open_model("semantic_text", config, fallback="基本歌詞配對")
    if model is None:
        return None
    try:
        ids = Tokenizer(model.paths[1])(texts)
        return normalize(model.run(ids, check_cancelled))
    except Exception as exc:
        logger.warning("text encoder failed (%s: %s)", type(exc).__name__, exc, extra={"report": True})
        inference.note("歌詞語意模型執行失敗，已改用基本歌詞配對")
        return None
    finally:
        model.close()
