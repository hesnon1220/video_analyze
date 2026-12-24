from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

SceneChunkFn = Callable[[Path, list[dict[str, Any]]], list[dict[str, Any]]]


def map_scene_chunks(
    video_path: Path,
    scenes: list[dict[str, Any]],
    process_chunk: SceneChunkFn,
    workers: int,
) -> list[dict[str, Any]]:
    workers = max(1, int(workers or 1))
    if workers == 1 or len(scenes) <= 1:
        return process_chunk(video_path, scenes)
    chunks = _split_chunks(scenes, workers)
    with ThreadPoolExecutor(max_workers=len(chunks), thread_name_prefix="amv-scene") as pool:
        parts = list(pool.map(lambda chunk: process_chunk(video_path, chunk), chunks))
    merged: list[dict[str, Any]] = []
    for part in parts:
        merged.extend(part)
    return merged


def _split_chunks(scenes: list[dict[str, Any]], workers: int) -> list[list[dict[str, Any]]]:
    count = min(max(1, workers), len(scenes))
    size = (len(scenes) + count - 1) // count
    return [scenes[index : index + size] for index in range(0, len(scenes), size)]
