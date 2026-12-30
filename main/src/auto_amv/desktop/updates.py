"""Let the settings page follow and control updates.

The native launcher checks, downloads and applies releases. Both sides talk through files in state/.
The launcher looks for this file to know that a release understands that exchange.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from auto_amv import __version__
from auto_amv.core import machine
from auto_amv.core.portable import replace_file

# Raise this when older releases can no longer read the stored data. Rolling back then restores a backup.
DATA_SCHEMA = 1
MODES = ("auto", "notify", "manual")
CONTROL = "@autoamv "


class UpdateError(ValueError):
    pass


def _read(path: Path) -> dict:
    for _ in range(3):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            time.sleep(0.05)
    return {}


def _write(path: Path, data: dict) -> None:
    temp = path.with_name(path.name + ".backend.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    replace_file(temp, path)


def self_check(url: str, token: str) -> None:
    """Prove that a freshly switched release serves its data before the launcher keeps it."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for path in ("/api/health", "/api/settings", "/api/projects", "/api/jobs", "/"):
        request = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {token}"})
        with opener.open(request, timeout=60) as response:
            body = response.read()
        if path == "/api/health":
            health = json.loads(body)
            if health.get("status") != "ok" or not health.get("ffmpeg"):
                raise RuntimeError("UpdateCheckError: health check failed")


class Updates:
    def __init__(self, home: Path, supported: bool, restart: Callable[[], None], headless: bool = False):
        self.state = Path(home) / "state"
        self.supported = supported
        self.restart = restart
        self.headless = headless
        self._lock = threading.Lock()
        self._restarting = False
        self._dismissed = ""

    def mode(self) -> str:
        mode = _read(self.state / "update-settings.json").get("mode")
        return mode if mode in MODES else "auto"

    @staticmethod
    def _busy(busy: Callable[[], bool]) -> bool:
        guard = machine.active_guard()
        return bool(busy() or (guard is not None and guard.busy()))

    def status(self, busy: Callable[[], bool] = lambda: False) -> dict:
        live = _read(self.state / "update-status.json") if self.supported else {}
        notice = live.get("notice") or None
        if notice and notice.get("at") == self._dismissed:
            notice = None
        mode = self.mode()
        return {
            "supported": self.supported, "current": __version__, "mode": mode,
            "applies_on_start": bool(live.get("requested")) or (
                mode == "auto" and not live.get("paused") and bool((live.get("offer") or {}).get("automatic"))),
            "state": live.get("state") or ("checking" if self.supported else "idle"),
            "launcher": live.get("launcher", ""), "prerelease": "-" in __version__,
            "checked_at": live.get("checked_at", ""), "offer": live.get("offer") or None,
            "done": live.get("done", 0), "total": live.get("total", 0), "step": live.get("step", ""),
            "error": live.get("error", ""), "deferred": bool(live.get("deferred")),
            "previous": live.get("previous", ""), "can_rollback": bool(live.get("can_rollback")),
            "restores_backup": bool(live.get("restores_backup")),
            "paused": bool(live.get("paused")), "paused_major": live.get("paused_major", 0),
            "notice": notice, "busy": self._busy(busy) if self.supported else False,
            "headless": self.headless,
            "pending": _read(self.state / "update-command.json").get("action", "dismiss") != "dismiss",
        }

    def _require(self) -> None:
        if not self.supported:
            raise UpdateError("這份程式不支援線上更新")
        if self._restarting:
            raise UpdateError("程式正在重新啟動")

    def _command(self, action: str, version: str = "") -> None:
        _write(self.state / "update-command.json", {"action": action, "version": version})

    def set_mode(self, mode: str) -> dict:
        if mode not in MODES:
            raise UpdateError("不支援的更新方式")
        with self._lock:
            self._require()
            _write(self.state / "update-settings.json", {"mode": mode})
            if mode != "manual":
                self._command("auto")
        return self.status()

    def act(self, action: str, busy: Callable[[], bool]) -> dict:
        with self._lock:
            self._require()
            now = self.status()
            offer = now["offer"] or {}
            if action in ("apply", "rollback"):
                return self._switch(action, now, busy)
            if action == "dismiss":
                self._dismissed = (now["notice"] or {}).get("at", "")
                if now["state"] not in ("checking", "downloading") and not now["pending"]:
                    self._command("dismiss")
            elif action in ("check", "download", "resume", "clean"):
                if now["state"] in ("checking", "downloading") or now["pending"]:
                    raise UpdateError("正在處理更新，請稍候")
                if action == "download" and not offer:
                    raise UpdateError("目前沒有可下載的更新")
                if action == "clean" and not now["previous"]:
                    raise UpdateError("沒有可清除的舊版本")
                self._command(action, offer.get("version", ""))
            else:
                raise UpdateError("不支援的操作")
        return self.status(busy)

    def _switch(self, action: str, now: dict, busy: Callable[[], bool]) -> dict:
        if action == "apply" and now["state"] != "ready":
            raise UpdateError("更新還沒下載完成")
        if action == "rollback" and not now["can_rollback"]:
            raise UpdateError("找不到可回復的上一個版本")
        if self._busy(busy):
            raise UpdateError("還有工作正在進行，請等完成或取消後再試")
        _write(self.state / "update-request.json", {"action": action})
        self._restarting = True
        timer = threading.Timer(0.5, self.restart)
        timer.daemon = True
        timer.start()
        return {**now, "restarting": True}


current: Optional[Updates] = None
