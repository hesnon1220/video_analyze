from pathlib import Path

import pytest

from auto_amv.core.paths import PathSandboxError, ensure_within, job_dir, sanitize_filename


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("..\\..\\secret.mp4") == "secret.mp4"
    assert sanitize_filename("a b/c?.mp4") == "c_.mp4"


def test_ensure_within_blocks_escape(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    root.mkdir()
    inside = root / "ok.txt"
    inside.write_text("ok", encoding="utf-8")
    assert ensure_within(inside, root) == inside.resolve()
    with pytest.raises(PathSandboxError):
        ensure_within(tmp_path / "outside.txt", root)


def test_job_dir_rejects_invalid_id(tmp_path: Path) -> None:
    with pytest.raises(PathSandboxError):
        job_dir(tmp_path, "../etc")
