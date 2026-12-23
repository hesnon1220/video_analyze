from auto_amv.core.batches import BatchLimits, MediaBatchItem, plan_batches


def test_plan_batches_splits_by_count_size_and_duration() -> None:
    items = [
        MediaBatchItem("e02", 280 * 1024 * 1024, 1440),
        MediaBatchItem("e03", 260 * 1024 * 1024, 1440),
        MediaBatchItem("e04", 270 * 1024 * 1024, 1440),
        MediaBatchItem("e06", 290 * 1024 * 1024, 1440),
    ]
    batches = plan_batches(
        items,
        BatchLimits(max_count=4, max_bytes=800 * 1024 * 1024, max_duration_sec=3000),
    )
    assert len(batches) == 2
    assert [item.key for item in batches[0]] == ["e02", "e03"]
    assert [item.key for item in batches[1]] == ["e04", "e06"]


def test_plan_batches_keeps_oversized_file_alone() -> None:
    items = [
        MediaBatchItem("short", 40 * 1024 * 1024, 120),
        MediaBatchItem("huge", 900 * 1024 * 1024, 3600),
        MediaBatchItem("next", 40 * 1024 * 1024, 120),
    ]
    batches = plan_batches(
        items,
        BatchLimits(max_count=4, max_bytes=800 * 1024 * 1024, max_duration_sec=3000),
    )
    assert [[item.key for item in batch] for batch in batches] == [["short"], ["huge"], ["next"]]
