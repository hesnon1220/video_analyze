import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from auto_amv.core import error_report, machine
from auto_amv.core.error_report import Reporter, scrub

@pytest.fixture
def sink(tmp_path):
    sent = []
    reporter = Reporter(tmp_path / "r", "https://reports.example/errors", "development",
                        secrets=lambda: ["hunter2-secret"], send=lambda url, body: sent.append(json.loads(body)) or 202)
    error_report.install(reporter)
    reporter.sent = sent
    yield reporter
    error_report.install(None)


def boom(error):
    try:
        raise error
    except BaseException as exc:
        return exc


def test_scrub_removes_private_details():
    text = ("failed for hunter2-secret at C:\\Users\\alice\\My Videos\\ep1.mkv and /home/alice/x.json "
            "https://api.example.com/v1?key=abc Bearer abcdef123456 api_key=zzz111 me@example.com 192.168.1.20 "
            "song.mp3 'my private title' 「秘密」 さくら 0123456789abcdef0123456789abcdef")
    out = scrub(text, ["hunter2-secret"])
    for leak in ("hunter2", "alice", "Videos", "ep1", "example", "abcdef123456", "zzz111", "192.168", "song",
                 "private", "秘密", "さくら", "0123456789abcdef"):
        assert leak not in out, (leak, out)
    assert scrub("visit https://react.dev/errors/31?args[]=hidden now") == "visit <url> now"
    assert scrub("(see https://example.com/a)") == "(see <url>)"


def test_scrub_keeps_useful_details():
    assert scrub("'NoneType' object has no attribute 'shape'") == "'NoneType' object has no attribute 'shape'"
    assert scrub("Cannot read properties of undefined (reading 'clips')").endswith("(reading 'clips')")
    assert scrub("clip has 10 frames, expected 12") == "clip has 10 frames, expected 12"
    assert scrub("字幕處理失敗") == "字幕處理失敗"


def test_scrub_drops_media_tags():
    out = scrub("ffmpeg version 8.1\nInput #0, mov, from 'a.mp4':\n  Metadata:\n    title           : Secret Show\n"
                "Stream mapping:\n[libx264 @ 0x55d0c0] height not divisible by 2\nConversion failed!")
    assert "Secret Show" not in out and "height not divisible by 2" in out


def test_endpoints():
    ok = error_report.valid_endpoint
    assert ok("https://h.example/errors") and ok("http://127.0.0.1:1/errors", desktop=True)
    assert ok("http://reports:18100/errors") and not ok("http://reports/errors", desktop=True)
    assert not ok("http://h.example/errors") and not ok("file:///etc/passwd") and not ok("https://u:p@h/errors")


def test_logged_errors_are_reported_once(sink):
    log = logging.getLogger("auto_amv.test")
    for _ in range(3):
        try:
            raise ValueError("bad value hunter2-secret")
        except ValueError:
            log.exception("job %s failed", "user-content")
    log.warning("ignored warning")
    try:
        raise KeyError("x")
    except KeyError:
        log.warning("recovered", extra={"report": True})
    assert sink.flush()
    first, second = sink.sent
    assert first["kind"] == "ValueError" and first["where"] == "job %s failed"
    assert "hunter2" not in json.dumps(first) and "user-content" not in json.dumps(first)
    assert first["frames"][-1]["function"] == "test_logged_errors_are_reported_once"
    assert second["level"] == "warning"


def test_expected_conditions_are_skipped(sink):
    error_report.report_exception(boom(machine.ResourceStop("low disk")))
    error_report.report_exception(boom(RuntimeError("not enough disk space")))
    assert sink.status()["pending"] == 0


def test_queue_survives_outage_and_opt_out(sink):
    error_report.report_exception(boom(RuntimeError("one")))
    sink.send = lambda url, body: 503
    assert not sink.flush() and sink.status()["pending"] == 1
    assert sink.set_enabled(False)["pending"] == 0
    error_report.report_problem("Other", "two")
    assert sink.status()["pending"] == 0
    assert not Reporter(sink.folder, sink.endpoint, "development").active


def test_hourly_limit(sink):
    for i in range(error_report.MAX_PER_HOUR + 5):
        error_report.report_problem("Kind", "x", where=f"w{i}")
    assert sink.status()["pending"] == error_report.MAX_PER_HOUR


def test_thread_crash(sink, monkeypatch):
    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    error_report.install(sink)

    def run():
        raise LookupError("thread died")

    t = threading.Thread(target=run)
    t.start()
    t.join()
    sink.flush()
    assert sink.sent[0]["kind"] == "LookupError"


def test_api(monkeypatch, tmp_path):
    from auto_amv.api.app import create_app

    sent = []
    monkeypatch.setenv("AUTO_AMV_ERROR_REPORT_URL", "http://127.0.0.1:9/errors")
    monkeypatch.setattr(Reporter, "start", lambda self: None)
    from auto_amv.core.settings import get_settings

    get_settings.cache_clear()
    app = create_app()
    reporter = error_report.current()
    reporter.send = lambda url, body: sent.append(json.loads(body)) or 202

    @app.get("/api/test-boom/{item}")
    def test_boom(item: str):
        raise ZeroDivisionError("nope")

    @app.get("/api/test-io")
    def test_io():
        try:
            raise PermissionError("denied")
        except OSError as exc:
            raise HTTPException(status_code=500, detail="io") from exc

    try:
        client = TestClient(app, raise_server_exceptions=False)
        assert client.get("/api/test-boom/private").status_code == 500
        assert client.get("/api/test-io").status_code == 500
        assert client.get("/api/jobs/" + "a" * 32).status_code == 404
        reply = client.post("/api/error-reports/client", json={
            "kind": "TypeError", "message": "x is undefined", "page": "review", "origin": "render",
            "stack": "TypeError: x\n    at Ab (http://127.0.0.1:18090/assets/index-AbCd1234.js?v=1:10:20)"})
        assert reply.json() == {"accepted": True}
        reporter.flush()
        assert [(r["kind"], r["where"]) for r in sent] == [
            ("ZeroDivisionError", "GET /api/test-boom/{item}"), ("PermissionError", "GET /api/test-io"),
            ("TypeError", "render on review")]
        assert sent[2]["frames"] == [{"file": "assets/index-AbCd1234.js", "function": "Ab", "line": 10, "column": 20}]
        assert client.get("/api/error-reports").json()["last"]["kind"] == "TypeError"
        assert client.post("/api/error-reports/settings", json={"enabled": False}).json()["enabled"] is False
        reporter.set_enabled(True)
    finally:
        error_report.install(None)


def test_reports_are_posted_to_the_configured_address(tmp_path):
    received = []

    class Sink(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length)))
            self.send_response(202)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Sink)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        reporter = Reporter(tmp_path / "c", f"http://127.0.0.1:{server.server_port}/errors", "desktop")
        reporter.capture("backend", "ValueError", "clip failed", "here")
        assert reporter.flush()
        assert received[0]["kind"] == "ValueError"
        assert received[0]["message"] == "clip failed"
    finally:
        server.shutdown()
        server.server_close()
