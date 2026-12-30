"""Storage and scoring of semantic vectors.

Vectors live in work/embeddings/ as FP16. A scene only carries
{"file": ..., "row": ..., "model": ...} under "embedding".
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional

import numpy as np

from auto_amv.core.portable import replace_file

logger = logging.getLogger(__name__)
FOLDER = "embeddings"
LYRICS = "lyrics.npz"
_NAME = re.compile(r"[A-Za-z0-9_-]{1,80}")
_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_lock = threading.Lock()


def _save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temp.open("wb") as handle:
        np.savez(handle, **arrays)
    replace_file(temp, path)


def save(work_dir: Path, name: str, vectors: np.ndarray, model: str) -> list[dict[str, Any]]:
    """Store one video's vectors and return the reference for each row."""
    _save(Path(work_dir) / FOLDER / f"{name}.npz", vectors=np.asarray(vectors, np.float16))
    return [{"file": name, "row": row, "model": model} for row in range(len(vectors))]


def _load(path: Path) -> Optional[np.ndarray]:
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
        with np.load(path, allow_pickle=False) as data:
            vectors = _unit(data["vectors"])
    except (OSError, ValueError, KeyError, EOFError):
        return None
    with _lock:
        _cache[key] = vectors
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return vectors


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _key(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).lower().split()).encode("utf-8")).hexdigest()[:20]


def load_lyrics(work_dir: Path, model: str) -> dict[str, np.ndarray]:
    try:
        with np.load(Path(work_dir) / FOLDER / LYRICS, allow_pickle=False) as data:
            if str(data["model"]) != model:
                return {}
            return dict(zip(data["keys"].tolist(), _unit(data["vectors"])))
    except (OSError, ValueError, KeyError, EOFError):
        return {}


def scene_model(videos: list[dict[str, Any]]) -> str:
    for video in videos or []:
        for scene in video.get("scenes") or []:
            ref = scene.get("embedding")
            if isinstance(ref, dict) and ref.get("model"):
                return str(ref["model"])
    return ""


def _missing_lyrics(lyrics: list[dict[str, Any]], known: dict[str, np.ndarray]) -> dict[str, str]:
    from auto_amv.pipeline import semantic

    missing: dict[str, str] = {}
    for line in lyrics:
        text = str(line.get("text") or "").strip()
        cleaned = semantic.clean_lyric(text)
        if cleaned and _key(text) not in known:
            missing[_key(text)] = cleaned
    return missing


def lyrics_pending(work_dir: Path, lyrics: Optional[list[dict[str, Any]]]) -> bool:
    """Cheap check for lyric lines added or edited after the vectors were stored."""
    if not lyrics or not (Path(work_dir) / FOLDER).is_dir():
        return False
    from auto_amv.pipeline import semantic

    return bool(_missing_lyrics(lyrics, load_lyrics(work_dir, semantic.MODEL_ID)))


def catch_up_lyrics(work_dir: Path, videos: list[dict[str, Any]], lyrics: Optional[list[dict[str, Any]]],
                    config: Optional[dict[str, Any]], download: bool = True) -> None:
    """Encode lyrics that arrived after analysis. Failure only leaves them to keyword matching."""
    if not scene_model(videos) or not lyrics:
        return
    from auto_amv.pipeline import inference

    try:
        if not inference.feature_on(config, "semantic"):
            return
        if not download:
            from auto_amv.pipeline.stems import onnx_model_directories

            folders = onnx_model_directories(config)
            if any(inference.find_model(spec, folders) is None for spec in inference.bundle("semantic_text").files):
                return
        prepare_lyrics(work_dir, videos, lyrics, config)
    except Exception as exc:
        logger.warning("lyric vectors unavailable (%s)", type(exc).__name__)


def prepare_lyrics(work_dir: Path, videos: list[dict[str, Any]], lyrics: Optional[list[dict[str, Any]]],
                   config: Optional[dict[str, Any]]) -> None:
    """Encode lyric lines that have no stored vector yet. Does nothing without scene vectors."""
    model = scene_model(videos)
    if not model or not lyrics:
        return
    from auto_amv.pipeline import semantic

    if model != semantic.MODEL_ID:
        return
    known = load_lyrics(work_dir, model)
    missing = _missing_lyrics(lyrics, known)
    if not missing:
        return
    vectors = semantic.encode_texts(list(missing.values()), config)
    if vectors is None:
        return
    known.update(zip(missing, vectors))
    try:
        _save(Path(work_dir) / FOLDER / LYRICS, keys=np.array(list(known)),
              vectors=np.stack(list(known.values())).astype(np.float16), model=np.array(model))
    except OSError as exc:
        logger.warning("cannot store lyric vectors (%s)", type(exc).__name__)


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b.T, on the GPU only when the product is large and PyTorch already uses it."""
    if a.shape[0] * b.shape[0] * a.shape[1] > 2e10:
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            from auto_amv.pipeline.inference import GPU_LOCK

            try:
                with GPU_LOCK, torch.inference_mode():
                    return (torch.from_numpy(a).cuda() @ torch.from_numpy(b).cuda().T).cpu().numpy()
            except Exception:
                pass
    return a @ b.T


def _standardize(values: np.ndarray, axis=None) -> np.ndarray:
    mean = values.mean(axis=axis, keepdims=True)
    std = values.std(axis=axis, keepdims=True)
    return (values - mean) / np.maximum(std, 1e-4)


class SemanticIndex:
    """Scores between the scenes and lyrics of one job. Missing vectors yield None or 0."""

    def __init__(self, keys: list[tuple[str, int]], vectors: np.ndarray, lyrics: dict[str, np.ndarray],
                 config: Optional[dict[str, Any]] = None):
        editing = (config or {}).get("editing") or {}
        self.lyric_weight = float(editing.get("semantic_lyric_weight", 0.12))
        self.continuity = float(editing.get("semantic_continuity", 0.08))
        self.contrast = float(editing.get("semantic_contrast", 0.08))
        self.duplicate = float(editing.get("semantic_duplicate", 0.97))
        self.rows = {key: i for i, key in enumerate(keys)}
        self.vectors = vectors
        sample = vectors[:: max(1, len(vectors) // 400)]
        pairs = matmul(sample, sample)[np.triu_indices(len(sample), 1)] if len(sample) > 1 else np.zeros(1)
        self.mean, self.std = float(pairs.mean()), max(float(pairs.std()), 0.02)
        self.lyric_rows = {key: i for i, key in enumerate(lyrics)}
        self.lyric_scores = np.zeros((0, len(vectors)), np.float32)
        if lyrics:
            raw = matmul(np.stack(list(lyrics.values())), vectors)
            if len(lyrics) >= 4:
                # Remove each scene's tendency to match every line.
                raw = raw - raw.mean(axis=0, keepdims=True)
            self.lyric_scores = np.clip(_standardize(raw, axis=1), -2.5, 2.5)
        self._spans: dict[tuple[float, float], Optional[np.ndarray]] = {}
        self._span_lyrics: Optional[list] = None

    def row(self, video_id: Any, scene_id: Any) -> Optional[int]:
        try:
            return self.rows.get((str(video_id), int(scene_id)))
        except (TypeError, ValueError):
            return None

    def similarity(self, a: Optional[int], b: Optional[int]) -> Optional[float]:
        if a is None or b is None:
            return None
        return float(self.vectors[a] @ self.vectors[b])

    def span_scores(self, lyrics: list[dict[str, Any]], start: float, end: float) -> Optional[np.ndarray]:
        """Standardized match of every scene with the lyrics heard in [start, end)."""
        if not self.lyric_rows or not lyrics:
            return None
        if lyrics is not self._span_lyrics:
            self._spans.clear()
            self._span_lyrics = lyrics
        span = (start, end)
        if span not in self._spans:
            rows = []
            for line in lyrics:
                begin = float(line.get("start") or 0.0)
                finish = float(line.get("end") or begin)
                if finish > start and begin < end:
                    row = self.lyric_rows.get(_key(str(line.get("text") or "").strip()))
                    if row is not None:
                        rows.append(row)
            self._spans[span] = self.lyric_scores[rows].mean(axis=0) if rows else None
        return self._spans[span]

    def lyric_bonus(self, scores: Optional[np.ndarray], row: Optional[int]) -> float:
        if scores is None or row is None:
            return 0.0
        return self.lyric_weight * float(scores[row])

    def flow_bonus(self, a: Optional[int], b: Optional[int], same_section: Optional[bool]) -> float:
        """Reward continuity inside a section and contrast across sections."""
        similarity = self.similarity(a, b)
        if similarity is None or same_section is None:
            return 0.0
        z = max(-2.0, min(2.0, (similarity - self.mean) / self.std)) / 2.0
        return self.continuity * z if same_section else -self.contrast * z

    def near_duplicate(self, a: Optional[int], b: Optional[int]) -> bool:
        similarity = self.similarity(a, b)
        return similarity is not None and similarity >= self.duplicate


def build_index(work_dir: Optional[Path], videos: list[dict[str, Any]],
                config: Optional[dict[str, Any]] = None) -> Optional[SemanticIndex]:
    """Index for planning, or None when fewer than two scenes have vectors."""
    if work_dir is None:
        return None
    model = scene_model(videos)
    if not model:
        return None
    keys, rows, files = [], [], {}
    for video in videos:
        for scene in video.get("scenes") or []:
            ref = scene.get("embedding")
            if not isinstance(ref, dict) or ref.get("model") != model:
                continue
            name, row = str(ref.get("file") or ""), ref.get("row")
            if not _NAME.fullmatch(name) or not isinstance(row, int):
                continue
            if name not in files:
                files[name] = _load(Path(work_dir) / FOLDER / f"{name}.npz")
            vectors = files[name]
            if vectors is None or vectors.ndim != 2 or not 0 <= row < len(vectors):
                continue
            keys.append((str(video.get("id")), int(scene.get("id") or 0)))
            rows.append(vectors[row])
    if len(rows) < 2 or len({len(r) for r in rows}) != 1:
        return None
    return SemanticIndex(keys, np.stack(rows), load_lyrics(Path(work_dir), model), config)


_scope: ContextVar[Optional[str]] = ContextVar("auto_amv_embeddings", default=None)


@contextmanager
def storage_scope(folder: Optional[str]):
    """Folder for in-process tools whose config has been stripped of runtime settings."""
    token = _scope.set(folder or None)
    try:
        yield
    finally:
        _scope.reset(token)


def index_for(config: Optional[dict[str, Any]], videos: list[dict[str, Any]]) -> Optional[SemanticIndex]:
    """Index using the work folder recorded in config["runtime"]["work_dir"]."""
    folder = ((config or {}).get("runtime") or {}).get("work_dir") or _scope.get()
    return build_index(Path(folder), videos, config) if folder else None
