from auto_amv.core.public_errors import public_job_error, public_upload_error


def test_upload_error_explains_small_file() -> None:
    assert "太小" in public_upload_error("video file is too small")


def test_job_error_hides_paths() -> None:
    message = public_job_error(RuntimeError(r"failed at F:\work\video_analyze\output\jobs\abc"))
    assert "F:\\" not in message
    assert "output" not in message
