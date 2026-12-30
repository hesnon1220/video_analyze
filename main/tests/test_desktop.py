import json
import logging
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from auto_amv.core import portable
from auto_amv.core.logging import setup_logging
from auto_amv.core.resources import _read_cpu_times
from auto_amv.core.settings import FixedSettings, Settings, install_settings
from auto_amv.core.stage_meter import current_rss_mb
from auto_amv.desktop import launcher, webfonts
from auto_amv.desktop.relocate import MARKER, relocate_data
from auto_amv.pipeline import composer, stems, subtitles
from auto_amv.pipeline.fonts import ass_filter
from auto_amv.pipeline.lyrics import detect_subtitle_font
from auto_amv.pipeline.probe import MediaProbeError, probe_media, run_command

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
JOB = "a" * 32


def make_layout(home: Path) -> launcher.Layout:
    ids = {"app": "1.0.0", "runtime": "cpu", "tools": "t1"}
    for kind, name in ids.items():
        (home / "components" / kind / name).mkdir(parents=True)
    (home / "state").mkdir()
    (home / "state" / "current.json").write_text(json.dumps(ids))
    layout = launcher.load_layout(home)
    (layout.app / "main" / "configs").mkdir(parents=True)
    shutil.copy(CONFIG, layout.app / "main" / "configs")
    (layout.app / "frontend" / "assets").mkdir(parents=True)
    (layout.app / "frontend" / "index.html").write_text("<html>app</html>")
    (layout.app / "frontend" / "assets" / "app.js").write_text("1")
    launcher.prepare_folders(layout)
    return layout


def test_split_directories(tmp_path):
    plain = FixedSettings(root=tmp_path)
    assert plain.output_dir == tmp_path / "output" and plain.models_dir == tmp_path / "models"
    split = FixedSettings(root=tmp_path / "app", userdata_dir=tmp_path / "u", models_root=tmp_path / "m")
    assert split.jobs_dir == tmp_path / "u" / "output" / "jobs"
    assert split.logs_dir == tmp_path / "u" / "logs"
    assert split.models_dir == tmp_path / "m"


def test_desktop_settings_ignore_host(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "host-key")
    monkeypatch.setenv("AUTO_AMV_LLM_MODEL", "host-model")
    (tmp_path / ".env").write_text("AUTO_AMV_CPU_THREADS=3\n")
    monkeypatch.chdir(tmp_path)
    settings = launcher.build_settings(make_layout(tmp_path / "home"), 18090, "t" * 32)
    settings.validate_runtime()
    assert settings.is_desktop and settings.auth_required
    assert settings.llm_api_key == "" and settings.llm_model == "gpt-4o-mini" and settings.cpu_threads == 0
    with pytest.raises(ValueError):
        FixedSettings(env="desktop", host="0.0.0.0").validate_runtime()
    assert Settings(_env_file=None).llm_api_key == "host-key"


def test_layout_and_environment(tmp_path):
    layout = make_layout(tmp_path)
    (layout.userdata / "tmp" / "junk").write_text("x")
    launcher.prepare_folders(layout)
    assert not any((layout.userdata / "tmp").iterdir())
    host = {"AUTO_AMV_ENV": "production", "OPENAI_API_KEY": "k", "PYTHONPATH": "/x", "PATH": "/host/bin",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows"), "OMP_NUM_THREADS": "64", "TZ": "UTC"}
    env = launcher.backend_environment(layout, host)
    assert "AUTO_AMV_ENV" not in env and "OPENAI_API_KEY" not in env and "PYTHONPATH" not in env
    assert env["TZ"] == "UTC" and "OMP_NUM_THREADS" not in env and "/host/bin" not in env["PATH"]
    for key in ("TEMP", "TMPDIR", "HF_HOME", "NUMBA_CACHE_DIR", "XDG_CONFIG_HOME", "CUDA_CACHE_PATH"):
        assert Path(env[key]).is_relative_to(layout.userdata)
    assert env["ORT_DISABLE_TELEMETRY"] == "1"
    (tmp_path / "state" / "current.json").write_text(json.dumps({"app": "../x"}))
    with pytest.raises(RuntimeError):
        launcher.load_layout(tmp_path)


def test_port_fallback_and_single_instance(tmp_path):
    first = launcher.bind_socket(0)
    first.listen()
    second = launcher.bind_socket(first.getsockname()[1])
    assert second.getsockname()[1] != first.getsockname()[1]
    first.close()
    second.close()
    lock = launcher.acquire_lock(tmp_path / "lock")
    assert lock is not None and launcher.acquire_lock(tmp_path / "lock") is None
    lock.close()


def test_bundled_tools_and_models(tmp_path, monkeypatch):
    assert portable.resolve_command(["ffmpeg", "-v"]) == ["ffmpeg", "-v"]
    monkeypatch.setenv("AUTO_AMV_TOOLS_DIR", str(tmp_path))
    monkeypatch.setenv("AUTO_AMV_MODELS_ROOT", str(tmp_path / "m"))
    assert Path(portable.resolve_command(["ffprobe"])[0]).parent == tmp_path
    with pytest.raises(MediaProbeError):
        run_command(["ffmpeg", "-version"], timeout=5)
    assert stems.onnx_model_directories({"runtime": {"models_dir": "/old"}})[0] == tmp_path / "m"
    from auto_amv.pipeline import inference

    monkeypatch.setattr(inference, "_nvidia_dirs", lambda: [])
    assert inference._load_cuda_libraries() is False


def test_process_output_is_utf8():
    code = "import sys; sys.stdout.buffer.write('字幕'.encode() + b'\\xff')"
    assert run_command([sys.executable, "-c", code], timeout=30).stdout == "字幕\ufffd"


def test_replace_retries_on_windows(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked")
        real(a, b)

    (tmp_path / "a").write_text("x")
    monkeypatch.setattr(portable, "IS_WINDOWS", True)
    monkeypatch.setattr(portable.os, "replace", flaky)
    portable.replace_file(tmp_path / "a", tmp_path / "b")
    assert len(calls) == 3 and (tmp_path / "b").exists()


def test_resources_and_logging(tmp_path):
    idle, total = _read_cpu_times()
    assert 0 <= idle <= total and total > 0
    assert current_rss_mb() > 0
    setup_logging(tmp_path)
    handler = logging.getLogger().handlers[0]
    assert handler.maxBytes > 0 and handler.backupCount > 0
    logging.getLogger().removeHandler(handler)
    handler.close()


def test_image_written_to_unicode_path(tmp_path):
    from auto_amv.pipeline.timeline_qa import _write_image

    folder = tmp_path / "中文 路徑"
    folder.mkdir()
    _write_image(folder / "圖.png", np.zeros((4, 4, 3), np.uint8))
    assert (folder / "圖.png").read_bytes().startswith(b"\x89PNG")


def _store(output: Path, payload) -> Path:
    path = output / "jobs" / JOB / "work" / "edit_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("old,sep", [("/home/me/AutoAMV/userdata/output", "/"), ("D:\\舊 位置\\output", "\\")])
def test_relocation(tmp_path, old, sep):
    output = tmp_path / "new"
    clip = sep.join([old, "jobs", JOB, "input", "v.mp4"])
    path = _store(output, {"clips": [{"video_path": clip, "text": "hello /world"}], clip: 1,
                           "other": old + "2" + sep + "x", "api": "/api/jobs"})
    (output / MARKER).write_text(json.dumps({"output": old, "models": str(tmp_path / "m")}))
    assert relocate_data(output, tmp_path / "m") == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    moved = str(output / "jobs" / JOB / "input" / "v.mp4")
    assert data["clips"][0] == {"video_path": moved, "text": "hello /world"}
    assert data[moved] == 1 and data["other"].startswith(old + "2") and data["api"] == "/api/jobs"
    assert relocate_data(output, tmp_path / "m") == 0


def test_relocation_without_marker(tmp_path):
    path = _store(tmp_path, {"clips": [{"video_path": f"/app/output/jobs/{JOB}/input/v.mp4"}]})
    assert relocate_data(tmp_path, tmp_path / "m") == 1
    assert json.loads(path.read_text())["clips"][0]["video_path"].startswith(str(tmp_path))


def test_font_filter_paths(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    with ass_filter(work) as plain:
        assert plain == "ass=lyrics.ass"
    for name in ("fonts", "字型 dir"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "NotoSansCJK-Regular.ttc").write_bytes(b"x")
        (folder / "NotoSerifCJK-Regular.ttc").write_bytes(b"x")
        (work / "lyrics.ass").write_text("Noto Sans CJK TC")
        monkeypatch.setenv("AUTO_AMV_FONTS_DIR", str(folder))
        assert detect_subtitle_font() == "Noto Sans CJK TC"
        with ass_filter(work) as value:
            relative = value.split("fontsdir=")[1]
            assert relative.isascii() and " " not in relative
            assert (work / relative / "NotoSansCJK-Regular.ttc").is_file()
    assert [p.name for p in work.iterdir()] == ["lyrics.ass"]


def test_extract_font_face(tmp_path):
    face = struct.pack(">4sHHHH", b"OTTO", 1, 0, 0, 0) + struct.pack(">4sIII", b"CFF ", 0, 44, 3)
    collection = b"ttcf" + struct.pack(">III", 0x10000, 1, 16) + face + b"abc"
    single = webfonts.extract_face(collection, 0)
    assert single[:4] == b"OTTO" and single[28:31] == b"abc"
    assert webfonts.load(tmp_path, "../x.otf") is None


def _real_fonts():
    folder = Path(os.environ.get("AUTO_AMV_TEST_FONTS") or portable.SYSTEM_FONTS)
    return folder if (folder / "NotoSansCJK-Regular.ttc").is_file() else None


@pytest.mark.skipif(shutil.which("ffmpeg") is None or _real_fonts() is None, reason="needs ffmpeg and fonts")
def test_render_with_bundled_fonts_in_unicode_path(tmp_path, monkeypatch):
    base = tmp_path / "剪輯 it's, [1]"
    fonts = base / "字型"
    fonts.mkdir(parents=True)
    for font in _real_fonts().glob("NotoSansCJK-*.ttc"):
        shutil.copyfile(font, fonts / font.name)
    monkeypatch.setenv("AUTO_AMV_FONTS_DIR", str(fonts))
    subtitles._font_info.cache_clear()
    try:
        assert subtitles._font_info("Noto Sans CJK TC", False)[0] is not None
        source, audio = base / "v.mp4", base / "a.wav"
        run_command(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=black:s=640x360:d=3:r=24",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], 60)
        run_command(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=d=2", str(audio)], 60)
        clip = {"index": 0, "video_path": str(source), "timeline_start": 0.0, "timeline_end": 2.0,
                "source_start": 0.0, "source_duration": 2.0, "window_start": 0.0, "window_end": 3.0}
        config = {"render": {"width": 640, "height": 360, "fps": "24", "preset": "ultrafast",
                             "subtitle_output": "burn", "burn_subtitles": True, "end_card_sec": 1.0},
                  "subtitles": dict(subtitles.DEFAULTS)}
        work = base / "render"
        composer.render_edit({"clips": [clip]}, audio, work, base / "out.mp4", config, [base],
                             [{"start": 0.0, "end": 2.0, "text": "字幕測試"}])
        assert probe_media(base / "out.mp4")["duration"] > 2.5
        frame = portable.run_process(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(work / "video_sub.mp4"),
                                      "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                     capture_output=True).stdout
        assert max(frame) > 128
        assert not list(work.glob("fonts_*"))
    finally:
        subtitles._font_info.cache_clear()


@pytest.fixture
def desktop_client(tmp_path):
    from auto_amv.api.app import create_app

    settings = launcher.build_settings(make_layout(tmp_path), 18090, "secret-token", 0)
    settings.recover_jobs = False
    settings.max_request_mb = 1
    install_settings(settings)
    try:
        yield TestClient(create_app(), base_url="http://127.0.0.1:18090")
    finally:
        install_settings(None)


def test_frontend_and_desktop_guard(desktop_client):
    client = desktop_client
    page = client.get("/")
    assert page.status_code == 200 and "app" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-frame-options"] == "DENY"
    assert client.get("/projects/x").text == page.text
    script = client.get("/assets/app.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "immutable" in script.headers["cache-control"]
    for missing in ("/assets/none.js", "/docs", "/boot.py", "/..%2f..%2fmain/configs/default.yaml"):
        assert client.get(missing).status_code == 404
    assert client.get("/", headers={"host": "evil.test"}).status_code == 400

    assert client.get("/api/jobs").status_code == 401
    assert client.get("/desktop/enter?token=wrong").status_code == 401
    entered = client.get("/desktop/enter?token=secret-token", follow_redirects=False)
    assert "samesite=strict" in entered.headers["set-cookie"].lower()
    assert client.get("/api/jobs").status_code == 200
    assert client.get("/api/projects").status_code == 200
    assert client.get("/api/nothing").status_code == 404
    assert client.post("/api/settings/reset", headers={"origin": "http://evil.test"}).status_code == 403
    assert client.get("/api/jobs", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.post("/api/settings/reset", headers={"origin": "http://127.0.0.1:18090"}).status_code == 200

    assert client.get("/api/desktop/storage").status_code == 404
    big = b"x" * (1024 * 1024 + 1)
    assert client.post("/api/settings", content=big).status_code == 413
    assert client.post("/api/settings", content=iter([big[:600000], big[600000:]])).status_code == 413


def test_custom_storage_layout(tmp_path):
    home, store = tmp_path / "home", tmp_path / "store"
    make_layout(home)
    store.mkdir()
    shutil.move(str(home / "components"), str(store / "components"))
    (home / "state" / "locations.json").write_text(json.dumps({"storage": str(store)}))
    layout = launcher.load_layout(home)
    assert layout.home == home.resolve()
    assert layout.runtime == store.resolve() / "components" / "runtime" / "cpu"
    assert layout.userdata == store.resolve() / "userdata" and layout.models == store.resolve() / "models"


def test_storage_api(desktop_client, tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from auto_amv.desktop import storage

    client = desktop_client
    assert client.get("/api/desktop/storage").status_code == 401
    client.get("/desktop/enter?token=secret-token")
    layout = launcher.load_layout(tmp_path)
    request = tmp_path / "state" / storage.REQUEST
    request.write_text(json.dumps({"error": "no space"}))
    restarted = threading.Event()
    service = storage.Storage(layout, tmp_path / "launcher", {}, restarted.set, picker=True)
    monkeypatch.setattr(storage, "current", service)
    target = str(tmp_path / "elsewhere")

    def fake(args, **kwargs):
        if args[1] == "--pick-folder":
            reply = {"path": target}
        elif args[1].endswith("bad"):
            reply = {"error": "cannot write"}
        else:
            reply = {"path": args[1].split("=", 1)[1], "free": 10}
        return SimpleNamespace(stdout=json.dumps(reply))

    monkeypatch.setattr(storage, "run_process", fake)
    status = client.get("/api/desktop/storage").json()
    assert status["is_default"] and status["can_pick"] and status["error"] == "no space"
    assert not request.exists()
    assert client.post("/api/desktop/storage/pick").json()["path"] == target
    assert client.post("/api/desktop/storage/check", json={"path": "bad"}).json()["detail"] == "cannot write"
    assert client.post("/api/desktop/storage/check", json={"path": status["path"]}).json()["unchanged"]
    assert client.post("/api/desktop/storage", json={"path": status["path"]}).status_code == 409
    with pytest.raises(storage.StorageError):
        service.move(target, lambda: True)
    assert client.post("/api/desktop/storage", json={"path": target},
                       headers={"origin": "http://evil.test"}).status_code == 403
    assert client.post("/api/desktop/storage", json={"path": target}).json()["restarting"]
    assert json.loads(request.read_text(encoding="utf-8")) == {"target": target}
    assert restarted.wait(5)
