import json
import threading

import pytest

from auto_amv.core import error_report
from auto_amv.desktop import launcher, updates
from test_desktop import desktop_client, make_layout  # noqa: F401


def live(home, **values):
    (home / "state" / "update-status.json").write_text(json.dumps({"state": "idle", **values}), encoding="utf-8")


def taken(home, name="update-command.json"):
    path = home / "state" / name
    data = json.loads(path.read_text(encoding="utf-8"))
    path.unlink()
    return data


@pytest.fixture
def service(tmp_path):
    (tmp_path / "state").mkdir()
    restarted = threading.Event()
    found = updates.Updates(tmp_path, True, restarted.set)
    found.restarted = restarted
    return found


idle = lambda: False  # noqa: E731
OFFER = {"version": "5.0.0", "automatic": True}


def test_commands(service, tmp_path):
    assert service.status()["state"] == "checking" and service.status()["mode"] == "auto"
    live(tmp_path)
    with pytest.raises(updates.UpdateError):
        service.act("download", idle)
    assert service.act("check", idle)["pending"]
    with pytest.raises(updates.UpdateError):
        service.act("check", idle)
    assert taken(tmp_path)["action"] == "check"

    live(tmp_path, state="available", offer=OFFER)
    service.act("download", idle)
    assert taken(tmp_path) == {"action": "download", "version": "5.0.0"}

    assert service.set_mode("manual")["mode"] == "manual"
    assert not (tmp_path / "state" / "update-command.json").exists()
    service.set_mode("notify")
    assert taken(tmp_path)["action"] == "auto"
    for bad in (lambda: service.set_mode("x"), lambda: service.act("x", idle), lambda: service.act("clean", idle)):
        with pytest.raises(updates.UpdateError):
            bad()


def test_switch_waits_for_work(service, tmp_path):
    live(tmp_path, state="available", offer=OFFER)
    with pytest.raises(updates.UpdateError):
        service.act("apply", idle)
    with pytest.raises(updates.UpdateError):
        service.act("rollback", idle)
    live(tmp_path, state="ready", offer=OFFER)
    assert service.status()["applies_on_start"]
    with pytest.raises(updates.UpdateError):
        service.act("apply", lambda: True)
    assert service.act("apply", idle)["restarting"]
    assert taken(tmp_path, "update-request.json") == {"action": "apply"}
    assert service.restarted.wait(5)


def test_dismiss(service, tmp_path):
    live(tmp_path, state="downloading", notice={"kind": "updated", "text": "ok", "at": "t1"})
    assert service.act("dismiss", idle)["notice"] is None


def test_unsupported(tmp_path):
    service = updates.Updates(tmp_path, False, lambda: None)
    assert service.status()["state"] == "idle"
    with pytest.raises(updates.UpdateError):
        service.act("check", idle)


def test_api(desktop_client, tmp_path, monkeypatch):  # noqa: F811
    client = desktop_client
    assert client.get("/api/desktop/updates").status_code == 401
    client.get("/desktop/enter?token=secret-token")
    assert client.get("/api/desktop/updates").status_code == 404
    monkeypatch.setattr(updates, "current", updates.Updates(tmp_path, True, lambda: None))
    live(tmp_path)
    assert client.get("/api/desktop/updates").json()["supported"]
    assert client.post("/api/desktop/updates/mode", json={"mode": "manual"}).json()["mode"] == "manual"
    assert client.post("/api/desktop/updates/apply").status_code == 409
    assert client.post("/api/desktop/updates/check", headers={"origin": "http://evil.test"}).status_code == 403
    assert client.post("/api/desktop/updates/check").json()["pending"]


def test_shell_code_location(tmp_path):
    layout = make_layout(tmp_path)
    assert layout.shell_command() == [str(layout.shell)]
    (layout.app / "shell").mkdir()
    (layout.app / "shell" / "package.json").write_text("{}")
    assert layout.shell_command()[1] == str(layout.app / "shell")


def test_report_address_can_change(tmp_path):
    sent = threading.Event()
    reporter = error_report.Reporter(tmp_path, "", "desktop", send=lambda url, body: sent.set() or 202)
    error_report.install(reporter)
    try:
        error_report.retarget("http://example.com/errors")
        assert not reporter.status()["configured"]
        error_report.retarget("https://reports.example/errors")
        assert reporter.capture("backend", "Boom", "broken")
        assert sent.wait(5)
        error_report.retarget("")
        assert not reporter.status()["configured"]
    finally:
        error_report.install(None)
