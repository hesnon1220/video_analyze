import json
from pathlib import Path

from auto_amv.core.exports import film_path, organize_output, publish_job_export, subtitle_path


def test_publish_job_export_moves_deliverables(tmp_path: Path) -> None:
    job_id = "a" * 32
    job_directory = tmp_path / "jobs" / job_id
    export_directory = tmp_path / "exports" / job_id
    (job_directory / "work" / "timeline_qa").mkdir(parents=True)
    (job_directory / "result.mp4").write_bytes(b"film")
    (job_directory / "result.ass").write_text("subs", encoding="utf-8")
    (job_directory / "work" / "timeline_qa" / "color_curve.png").write_bytes(b"png")

    publish_job_export(job_directory, export_directory, {"bpm": 96, "style": "lyrical"})

    assert (export_directory / "film.mp4").read_bytes() == b"film"
    assert (export_directory / "lyrics.ass").read_text(encoding="utf-8") == "subs"
    assert (export_directory / "timeline" / "color_curve.png").exists()
    assert not (job_directory / "result.mp4").exists()
    assert film_path(job_directory, export_directory) == export_directory / "film.mp4"
    assert subtitle_path(job_directory, export_directory) == export_directory / "lyrics.ass"
    manifest = json.loads((export_directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["bpm"] == 96


def test_organize_output_archives_loose_folders(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    jobs_root = output_dir / "jobs"
    exports_root = output_dir / "exports"
    (output_dir / "conan_hanzawa").mkdir(parents=True)
    (output_dir / "conan_hanzawa" / "result.mp4").write_bytes(b"old")
    job_id = "b" * 32
    job_directory = jobs_root / job_id
    job_directory.mkdir(parents=True)
    (job_directory / "job.json").write_text(json.dumps({"id": job_id, "status": "succeeded", "result": {"bpm": 90}}), encoding="utf-8")
    (job_directory / "result.mp4").write_bytes(b"job-film")

    organize_output(output_dir, jobs_root, exports_root)

    assert (output_dir / "archive" / "conan_hanzawa" / "result.mp4").exists()
    assert not (output_dir / "conan_hanzawa").exists()
    assert (exports_root / job_id / "film.mp4").read_bytes() == b"job-film"
