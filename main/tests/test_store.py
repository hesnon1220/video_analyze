import json
import threading
import time
from pathlib import Path

from auto_amv.jobs.store import JobStore


def test_job_reads_survive_concurrent_updates(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    record = store.create()
    job_id = record["id"]
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer() -> None:
        for index in range(80):
            store.update(job_id, progress=index % 100, message=f"step {index}")

    def reader() -> None:
        while not stop.is_set():
            try:
                payload = store.get(job_id)
                assert payload["id"] == job_id
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                return

    threads = [threading.Thread(target=writer) for _ in range(2)]
    threads.extend(threading.Thread(target=reader) for _ in range(4))
    for thread in threads[2:]:
        thread.start()
    for thread in threads[:2]:
        thread.start()
    for thread in threads[:2]:
        thread.join()
    stop.set()
    for thread in threads[2:]:
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert errors == []
    job_file = tmp_path / job_id / "job.json"
    assert json.loads(job_file.read_text(encoding="utf-8"))["id"] == job_id
    leftovers = list((tmp_path / job_id).glob(".job.*.tmp"))
    assert leftovers == []


def test_get_retries_empty_job_file(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    record = store.create()
    job_id = record["id"]
    job_file = tmp_path / job_id / "job.json"
    original = job_file.read_text(encoding="utf-8")

    def restore() -> None:
        time.sleep(0.02)
        job_file.write_text(original, encoding="utf-8")

    job_file.write_text("", encoding="utf-8")
    thread = threading.Thread(target=restore)
    thread.start()
    restored = store.get(job_id)
    thread.join()
    assert restored["id"] == job_id
