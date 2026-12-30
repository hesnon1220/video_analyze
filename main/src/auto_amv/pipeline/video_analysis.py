"""Analyze one video with two sequential decoding passes shared by every step."""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.machine import can_prefetch
from auto_amv.core.resources import scene_workers
from auto_amv.core.stage_meter import StageMeter, current_rss_mb
from auto_amv.pipeline import embeddings, frame_reader, inference, scene_detector, semantic, shot_model, text_detect
from auto_amv.pipeline.captions import CAPTION_RATIOS, describe_frames, describe_scenes
from auto_amv.pipeline.detection import blend_presence, character_fields, load_detector, score_characters
from auto_amv.pipeline.features import (QUALITY_RATIOS, WORK_FRAME_WIDTH, quality_fields, refresh_scene_text,
                                        rule_text_fields, score_scenes, with_text)
from auto_amv.pipeline.oped import clip_scenes_to_window
from auto_amv.pipeline.similarity import assign_scene_groups, drop_interstitial_scenes, is_interstitial_frame
from auto_amv.pipeline.textcheck import TEXT_CHECK_VERSION
from auto_amv.pipeline.vectors import attach_scene_vectors

logger = logging.getLogger(__name__)
Report = Callable[[str, str], None]
# Frames kept in memory while waiting for a batch.
BATCH_FRAMES = 40
PREFETCH_LIMIT = 400 * 1024 ** 2


class _Clock:
    def __init__(self):
        self.spent: dict[str, float] = defaultdict(float)

    @contextmanager
    def __call__(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.spent[name] += time.perf_counter() - started

    def record(self, meter: Optional[StageMeter], suffix: str, ok: bool = True) -> None:
        if meter is None:
            return
        rss = current_rss_mb()
        for name, seconds in self.spent.items():
            meter.record({"name": f"{name}:{suffix}", "elapsed_sec": round(seconds, 3), "peak_rss_mb": rss, "ok": ok})


@dataclass
class _Shot:
    scene: dict[str, Any]
    quality: list[int]
    caption: list[int]
    middle: int
    text: list[int]
    text_times: list[float]
    frames: dict[int, np.ndarray] = field(default_factory=dict)
    fields: dict[str, Any] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    images: list[np.ndarray] = field(default_factory=list)

    @property
    def wanted(self) -> set[int]:
        return {*self.quality, *self.caption, *self.text, self.middle}

    def pick(self, indexes: list[int]) -> list[np.ndarray]:
        return [self.frames[i] for i in indexes if i in self.frames]


def _plan(stream, origin: float, scene: dict[str, Any], with_text_model: bool, describe: bool) -> _Shot:
    start, end = float(scene["start_time"]), float(scene["end_time"])
    last = max(0, frame_reader.frame_index(stream, origin, end) - 1)

    def index(stamp: float) -> int:
        return min(last, frame_reader.frame_index(stream, origin, stamp))

    def at(ratios):
        return [index(start + max(end - start, 0.0) * r) for r in ratios]

    times = text_detect.sample_times(start, end) if with_text_model else []
    text = [index(t) for t in times]
    return _Shot(scene, at(QUALITY_RATIOS), at(CAPTION_RATIOS) if describe else [], index((start + end) / 2),
                 text, [origin + i / stream.fps for i in text])


def _collect(stream, origin: float, shots: list[_Shot], size, hardware, clock: _Clock) -> Iterator[_Shot]:
    """Yield shots in order once all their frames have arrived."""
    owners: dict[int, list[_Shot]] = defaultdict(list)
    for shot in shots:
        for i in shot.wanted:
            owners[i].append(shot)
    pending = deque(sorted(shots, key=lambda s: max(s.wanted)))
    reader = frame_reader.read_frames(stream, size, origin, None, "bgr24", owners.keys(), hardware)
    try:
        while True:
            with clock("decode"):
                item = next(reader, None)
            if item is None:
                break
            index, frame = item
            for shot in owners[index]:
                shot.frames[index] = frame
            while pending and max(pending[0].wanted) <= index:
                yield pending.popleft()
        yield from pending
    finally:
        reader.close()


def mark_static(scenes: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    threshold = float((config.get("editing") or {}).get("static_motion", 0.025))
    return [{**s, "static": float(s.get("motion") or 0.0) < threshold} if "motion" in s else dict(s) for s in scenes]


class VideoAnalyzer:
    """Holds the models for a run over several videos. Call close() when done."""

    def __init__(self, config: dict[str, Any], work_dir: Optional[Path] = None, meter: Optional[StageMeter] = None,
                 describe: bool = True, characters: bool = False):
        self.work_dir, self.meter, self.describe = work_dir, meter, describe
        self.configure(config, characters)
        self._models: dict[str, Any] = {}
        self._pool: Optional[ThreadPoolExecutor] = None
        self._ahead: dict[str, shot_model.Ahead] = {}
        self._lock = threading.Lock()
        self._closed = False

    def configure(self, config: dict[str, Any], characters: bool = False) -> None:
        self.config, self.characters = config, characters
        self.hardware = (config.get("scene_detection") or {}).get("hardware_decode")
        self.threshold = float((config.get("editing") or {}).get("text_threshold", 0.72))
        self.bands = text_detect.subtitle_bands(config)

    def __enter__(self) -> "VideoAnalyzer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for ahead in self._ahead.values():
                ahead.stop()
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None
            self._ahead.clear()
        for model in self._models.values():
            if model is not None:
                model.close()
        self._models.clear()

    def _model(self, name: str):
        if name not in self._models:
            model = None
            if inference.feature_on(self.config, name):
                if name == "text_detect":
                    model = text_detect.open_detector(self.config)
                elif name == "transnet":
                    model = inference.open_model(name, self.config, fallback="基本場景偵測")
                else:
                    model = inference.open_model(name, self.config, fallback="基本鏡頭描述")
            self._models[name] = model
        return self._models[name]

    def _drop(self, name: str, exc: Exception, message: str) -> None:
        logger.warning("%s failed (%s: %s)", name, type(exc).__name__, exc, extra={"report": True})
        inference.note(message)
        model = self._models.get(name)
        if model is not None:
            model.close()
        self._models[name] = None

    def prefetch(self, path: Path, window: dict[str, Any], early: bool = False) -> None:
        """Start decoding a video's thumbnails in the background. `early` is for before any model is loaded."""
        if str(path) in self._ahead:
            return
        if "transnet" in self._models or not early:
            if self._models.get("transnet") is None:
                return
        elif not (inference.feature_on(self.config, "transnet") and inference.model_expected("transnet", self.config)):
            return
        start, end = float(window["start"]), float(window["end"])
        size = (end - start) * 30 * 48 * 27 * 3
        if size > PREFETCH_LIMIT or not can_prefetch(size):
            return
        with self._lock:
            if self._closed or str(path) in self._ahead:
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="amv-prefetch")
            ahead = shot_model.Ahead(Path(path), start, end, self.hardware)
            self._pool.submit(copy_context().run, ahead.fill)
            self._ahead[str(path)] = ahead

    def decoding_ahead(self) -> bool:
        return any(ahead.busy for ahead in list(self._ahead.values()))

    def _scenes(self, path: Path, start: float, end: float) -> list[dict[str, Any]]:
        if "transnet" not in self._models:
            # Decoding starts first so that it overlaps with loading the model.
            self.prefetch(path, {"start": start, "end": end}, early=True)
        model = self._model("transnet")
        ahead = self._ahead.pop(str(path), None)
        if model is not None:
            try:
                scenes = scene_detector.model_scenes(model, path, self.config, start, end, ahead)
            finally:
                if ahead is not None:
                    ahead.stop()
            if scenes:
                return scenes
        elif ahead is not None:
            ahead.stop()
        return scene_detector._histogram_scenes(path, self.config, start_time=start, end_time=end)

    def analyze(self, path: Path, window: dict[str, Any], index: int = 0, count: int = 1,
                report: Optional[Report] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                allow_empty: bool = False) -> list[dict[str, Any]]:
        path = Path(path)
        report = report or (lambda stage, message: None)
        start, end = float(window["start"]), float(window["end"])
        clock = _Clock()
        ok = False
        try:
            with clock("scenes"):
                scenes = clip_scenes_to_window(self._scenes(path, start, end), start, end)
            if not scenes:
                if allow_empty:
                    return []
                raise ValueError(f"no story scenes after trimming OP/ED: {path.name}")
            report("quality", f"評估畫面品質：{path.name}")
            try:
                scenes = self._shared_pass(path, scenes, f"video_{index:02d}", clock, progress)
            except frame_reader.DecodeError as exc:
                logger.warning("shared decoding failed (%s), using separate passes", exc)
                scenes = self._separate_passes(path, scenes, clock, report, progress)
            if not scenes and not allow_empty:
                raise ValueError(f"no story scenes after trimming OP/ED: {path.name}")
            ok = True
        finally:
            clock.record(self.meter, path.name, ok)
        return attach_scene_vectors(assign_scene_groups(scenes, self.config), index, count, window)

    def _separate_passes(self, path, scenes, clock, report, progress):
        with clock("quality"):
            scenes = drop_interstitial_scenes(score_scenes(path, scenes, self.config, progress=progress))
        if not scenes:
            return scenes
        if self.describe:
            report("captions", f"描述鏡頭內容：{path.name}")
            with clock("captions"):
                scenes = mark_static(describe_scenes(path, scenes, self.config), self.config)
        if self.characters:
            report("characters", f"評估角色畫面：{path.name}")
            with clock("characters"):
                scenes = score_characters(path, scenes, self.config)
        return scenes

    def _scan(self, shots: list[_Shot], clock: _Clock) -> bool:
        detector = self._models.get("text_detect")
        if detector is None:
            return False
        frames, layout = [], []
        for shot in shots:
            chosen = [(t, shot.frames[i]) for t, i in zip(shot.text_times, shot.text) if i in shot.frames]
            layout.append([t for t, _ in chosen])
            frames += [f for _, f in chosen]
        try:
            with clock("quality"):
                results = iter(detector.scan(frames))
        except Exception as exc:
            self._drop("text_detect", exc, "文字偵測模型執行失敗，已改用規則式文字檢查")
            return False
        for shot, times in zip(shots, layout):
            shot.samples = [text_detect.make_sample(t, next(results)) for t in times]
        return True

    def _shared_pass(self, path: Path, scenes, name: str, clock: _Clock, progress) -> list[dict[str, Any]]:
        stream = frame_reader.open_stream(path)
        size = frame_reader.fit_size(stream, WORK_FRAME_WIDTH)
        origin = max(0.0, min(float(s["start_time"]) for s in scenes))
        with clock("quality"):
            use_model = self._model("text_detect") is not None
        encoder = None
        if self.describe:
            with clock("captions"):
                encoder = self._model("semantic")
        per_shot = 3 if encoder is not None and encoder.device == "cuda" else 1
        detector = None
        if self.characters:
            with clock("characters"):
                detector = load_detector(self.config)
        shots = [_plan(stream, origin, s, use_model, self.describe) for s in scenes]

        workers = scene_workers(self.config)
        pool = ThreadPoolExecutor(workers, thread_name_prefix="amv-text") if workers > 1 else None
        rules: deque = deque()

        def settle(limit: int) -> None:
            while len(rules) > limit:
                shot, future = rules.popleft()
                with clock("quality"):
                    shot.fields.update(future.result())

        def run_rules(shot: _Shot) -> None:
            frames = shot.pick(shot.quality)
            if pool is None:
                with clock("quality"):
                    shot.fields.update(rule_text_fields(frames, self.threshold))
            else:
                rules.append((shot, pool.submit(copy_context().run, rule_text_fields, frames, self.threshold)))
                settle(workers * 2)

        batch: list[_Shot] = []

        def flush() -> None:
            nonlocal use_model
            if not batch:
                return
            if use_model and not self._scan(batch, clock):
                use_model = False
                for shot in batch:
                    run_rules(shot)
            for shot in batch:
                shot.frames.clear()
            batch.clear()

        try:
            done = 0
            for shot in _collect(stream, origin, shots, size, self.hardware, clock):
                check_cancelled()
                done += 1
                if progress and (done == len(shots) or done % 8 == 0):
                    progress(done, len(shots))
                frames = shot.pick(shot.quality)
                with clock("quality"):
                    shot.fields = quality_fields(frames)
                if shot.fields["interstitial"]:
                    shot.frames.clear()
                    continue
                if self.describe:
                    with clock("captions"):
                        shot.fields.update(describe_frames(shot.pick(shot.caption)))
                        if encoder is not None:
                            shot.images = [semantic.pixels(f) for f in _views(shot, per_shot)]
                if self.characters:
                    with clock("characters"):
                        shot.fields.update(character_fields(shot.frames.get(shot.middle), detector))
                if use_model:
                    batch.append(shot)
                    if sum(len(s.text) for s in batch) >= BATCH_FRAMES:
                        flush()
                else:
                    run_rules(shot)
                    shot.frames.clear()
            flush()
            settle(0)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        kept = [s for s in shots if not s.fields.get("interstitial")]
        if any(s.samples for s in kept):
            text_detect.drop_watermarks([s.samples for s in kept])
        result = []
        for shot in kept:
            if "text_method" not in shot.fields:
                shot.fields.update(text_detect.summarize(shot.samples, self.bands), text_version=TEXT_CHECK_VERSION)
            result.append({**shot.scene, **shot.fields})
        if encoder is not None:
            with clock("captions"):
                result = self._embed(encoder, kept, result, name)
        if self.describe:
            result = mark_static(result, self.config)
        if self.characters:
            result = [blend_presence(s) for s in result]
        return result

    def _embed(self, encoder, shots: list[_Shot], scenes: list[dict[str, Any]], name: str):
        images = [image for shot in shots for image in shot.images]
        if not images:
            return scenes
        try:
            table = semantic.tag_table()
            encoded = semantic.encode_images(encoder, images)
            vectors, owners, at = [], [], 0
            for i, shot in enumerate(shots):
                if shot.images:
                    vectors.append(semantic.normalize(encoded[at:at + len(shot.images)].mean(0)))
                    owners.append(i)
                    at += len(shot.images)
            described = [semantic.describe(v, scenes[i], table) for v, i in zip(vectors, owners)]
            refs = embeddings.save(self.work_dir, name, np.stack(vectors), semantic.MODEL_ID) \
                if self.work_dir is not None else [None] * len(vectors)
        except Exception as exc:
            self._drop("semantic", exc, "畫面語意模型執行失敗，已改用基本鏡頭描述")
            return scenes
        for i, scene, ref in zip(owners, described, refs):
            scenes[i] = {**scene, "embedding": ref} if ref else scene
        return scenes

    def refresh_text(self, path: Path, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self._model("text_detect") is None or not scenes:
            return refresh_scene_text(path, scenes, self.config)
        clock = _Clock()
        try:
            stream = frame_reader.open_stream(path)
            origin = max(0.0, min(float(s["start_time"]) for s in scenes))
            shots = [_plan(stream, origin, s, True, False) for s in scenes]
            for shot in shots:
                shot.quality, shot.middle = [], shot.text[0]
            batch: list[_Shot] = []
            for shot in _collect(stream, origin, shots, frame_reader.fit_size(stream, WORK_FRAME_WIDTH),
                                 self.hardware, clock):
                batch.append(shot)
                if sum(len(s.text) for s in batch) >= BATCH_FRAMES:
                    if not self._scan(batch, clock):
                        return refresh_scene_text(path, scenes, self.config)
                    for s in batch:
                        s.frames.clear()
                    batch.clear()
            if batch and not self._scan(batch, clock):
                return refresh_scene_text(path, scenes, self.config)
        except frame_reader.DecodeError:
            return refresh_scene_text(path, scenes, self.config)
        text_detect.drop_watermarks([s.samples for s in shots])
        return [with_text(s.scene, {**text_detect.summarize(s.samples, self.bands),
                                    "text_version": TEXT_CHECK_VERSION}) for s in shots]


def _views(shot: _Shot, count: int) -> list[np.ndarray]:
    frames = shot.pick(shot.caption or shot.quality)
    usable = [f for f in frames if not is_interstitial_frame(f)] or frames
    if not usable:
        return []
    if count <= 1 or len(usable) < 3:
        return [usable[len(usable) // 2]]
    return [usable[0], usable[len(usable) // 2], usable[-1]]


def text_method(scenes: list[dict[str, Any]]) -> str:
    methods = {s.get("text_method") for s in scenes}
    return text_detect.METHOD if text_detect.METHOD in methods else "rules"
