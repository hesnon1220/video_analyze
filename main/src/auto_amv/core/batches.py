from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MediaBatchItem:
    key: str
    size_bytes: int
    duration_sec: float = 0.0


@dataclass(frozen=True)
class BatchLimits:
    max_count: int
    max_bytes: int
    max_duration_sec: float


def plan_batches(items: list[MediaBatchItem], limits: BatchLimits) -> list[list[MediaBatchItem]]:
    max_count = max(1, int(limits.max_count))
    max_bytes = max(1, int(limits.max_bytes))
    max_duration = max(0.0, float(limits.max_duration_sec))
    batches: list[list[MediaBatchItem]] = []
    current: list[MediaBatchItem] = []
    current_bytes = 0
    current_duration = 0.0

    def flush() -> None:
        nonlocal current, current_bytes, current_duration
        if current:
            batches.append(current)
            current = []
            current_bytes = 0
            current_duration = 0.0

    for item in items:
        size = max(0, int(item.size_bytes))
        duration = max(0.0, float(item.duration_sec or 0.0))
        overflow = bool(current) and (
            len(current) >= max_count
            or current_bytes + size > max_bytes
            or (max_duration > 0 and duration > 0 and current_duration + duration > max_duration)
        )
        if overflow:
            flush()
        current.append(item)
        current_bytes += size
        current_duration += duration
    flush()
    return batches
