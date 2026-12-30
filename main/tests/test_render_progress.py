import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from auto_amv.core.cancellation import JobCancelled
from auto_amv.pipeline import render_progress, runner
from auto_amv.pipeline.composer import render_edit
from auto_amv.pipeline.probe import MediaProbeError, run_command

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _recorder():
    seen = []
    return seen, lambda share, message: seen.append((share, message))


def test_stages_share_the_scale_and_never_go_back():
    seen, report = _recorder()
    with render_progress.tracking(report):
        render_progress.plan(Path("."), {"a": 1, "skipped": 0, "b": 3})
        render_progress.begin("a", "甲")
        render_progress.step(1, 2)
        render_progress.step(0, 2)
        render_progress.begin("b", "乙")
    assert seen == [(0.0, "甲"), (0.125, "甲 2/2"), (0.125, "甲 1/2"), (0.25, "乙")]
    render_progress.begin("a", "甲")
    assert len(seen) == 4


def test_encoded_frames_reads_the_latest_block(tmp_path):
    path = tmp_path / "p.txt"
    assert render_progress.encoded_frames(path) == 0
    block = "frame={}\nfps=30.0\n" + "x=1\n" * 50 + "progress=continue\n"
    path.write_bytes("".join(block.format(n) for n in range(0, 900, 30)).encode())
    assert render_progress.encoded_frames(path) == 870


def test_encode_reports_frames_and_cleans_up(tmp_path):
    seen, report = _recorder()

    def run(args, timeout, poll):
        Path(args[2].removeprefix("file:")).write_text("frame=50\nprogress=continue\n")
        poll()
        raise MediaProbeError("broken")

    with render_progress.tracking(report), pytest.raises(MediaProbeError):
        render_progress.plan(tmp_path, {"a": 1})
        render_progress.begin("a", "編碼")
        render_progress.encode(["ffmpeg", "out.mp4"], 10, 200, run=run)
    assert seen[-1] == (0.25, "編碼（此步驟 25%）")
    assert not list(tmp_path.iterdir())


def test_untracked_encode_runs_the_command_unchanged():
    calls = []
    render_progress.encode(["ffmpeg", "o"], 5, 10, cwd="w", run=lambda args, **kw: calls.append((args, kw)))
    assert calls == [(["ffmpeg", "o"], {"timeout": 5, "cwd": "w"})]


def test_poll_runs_while_waiting_and_can_stop_the_command():
    def stop():
        raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        run_command([sys.executable, "-c", "import time; time.sleep(30)"], 60, poll=stop)


def test_job_percentage_stays_in_range(tmp_path):
    seen = []
    with runner._render_reporter(lambda p, m: seen.append((p, m)), runner.RERENDER_START):
        render_progress.plan(tmp_path, {"a": 1, "b": 0})
        render_progress.begin("a", "甲")
        render_progress.begin("b", "乙")
    assert seen == [(10, "甲"), (89, "乙")]


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", *args], check=True, capture_output=True)


@needs_ffmpeg
def test_real_encode_moves_forward(tmp_path):
    seen, report = _recorder()
    folder = tmp_path / "素材 1"
    folder.mkdir()
    with render_progress.tracking(report):
        render_progress.plan(folder, {"a": 1})
        render_progress.begin("a", "編碼")
        render_progress.encode(["ffmpeg", "-y", "-re", "-f", "lavfi", "-i", "testsrc=s=160x90:r=24",
                                "-frames:v", "60", "-c:v", "libx264", "-preset", "ultrafast", "o.mp4"],
                               60, 60, cwd=str(folder))
    assert any(0 < share < 1 for share, _ in seen), seen
    assert [p.name for p in folder.iterdir()] == ["o.mp4"]


@needs_ffmpeg
@pytest.mark.parametrize("transition,extra", [("cut", []), ("dissolve", ["製作轉場"])])
def test_render_reports_every_stage(tmp_path, transition, extra):
    source, audio = tmp_path / "s.mp4", tmp_path / "a.wav"
    _ffmpeg("color=c=red:s=320x180:d=6:r=24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source))
    _ffmpeg("sine=frequency=440:duration=2", str(audio))
    clips = [{"index": i, "video_path": str(source), "timeline_start": float(i), "timeline_end": i + 1.0,
              "source_start": 0.8 + 2.2 * i, "source_duration": 1.0, "window_start": 0.0, "window_end": 6.0,
              "transition": transition if i else "cut"} for i in range(2)]
    config = {"render": {"width": 320, "height": 180, "fps": 24, "preset": "ultrafast", "crf": 28,
                         "end_card_sec": 1.0, "burn_subtitles": True}}
    seen, report = _recorder()
    with render_progress.tracking(report):
        render_edit({"clips": clips}, audio, tmp_path / "render", tmp_path / "o.mp4", config, [tmp_path],
                    lyrics=[{"start": 0.0, "end": 1.0, "text": "測試字幕"}])
    shares = [share for share, _ in seen]
    assert shares == sorted(shares) and shares[0] == 0 and 0.9 < shares[-1] < 1
    stages = list(dict.fromkeys(message.split(" ")[0].split("（")[0] for _, message in seen))
    assert stages == ["剪切片段", *extra, "合併片段", "加入片尾", "編碼成片", "壓上字幕", "合併音樂"]
    assert "剪切片段 2/2" in [message for _, message in seen]
