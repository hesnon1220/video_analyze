"""Let the settings page inspect and change where the desktop application keeps its files.

The native launcher owns the rules and performs the move while the backend is stopped.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from auto_amv.core import machine
from auto_amv.core.portable import replace_file, run_process

RESTART_CODE = 75
REQUEST = "storage-request.json"


class StorageError(ValueError):
    pass


class Storage:
    def __init__(self, layout, launcher: Optional[Path], env: dict, restart: Callable[[], None],
                 picker: bool = False, headless: bool = False):
        self.home = Path(layout.home)
        self.root = Path(layout.runtime).parents[2]
        self.launcher = str(launcher) if launcher else ""
        self.env = env
        self.restart = restart
        self.picker = bool(launcher) and picker
        self.headless = headless
        self._lock = threading.Lock()
        self._picking = threading.Lock()
        self._moving = False
        self.error = ""
        request = self.home / "state" / REQUEST
        try:
            data = json.loads(request.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("error"):
                self.error = str(data["error"])
                request.unlink()
        except (OSError, ValueError):
            pass

    def status(self) -> dict:
        usage = shutil.disk_usage(self.root)
        return {"path": str(self.root), "default_path": str(self.home), "is_default": self.root == self.home,
                "free": usage.free, "total": usage.total, "can_change": bool(self.launcher),
                "can_pick": self.picker, "headless": self.headless, "error": self.error}

    def _ask(self, *args: str, timeout: Optional[float] = 30) -> dict:
        if not self.launcher:
            raise StorageError("請用啟動程式開啟，才能變更存放位置")
        try:
            done = run_process([self.launcher, *args], capture_output=True, text=True, timeout=timeout,
                               env=self.env, cwd=str(self.home))
            data = json.loads(done.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise StorageError("無法檢查這個位置，請再試一次") from exc
        if data.get("error"):
            raise StorageError(str(data["error"]))
        return data

    def pick(self) -> dict:
        if not self.picker:
            raise StorageError("這裡無法開啟資料夾選擇視窗，請直接輸入路徑")
        if not self._picking.acquire(blocking=False):
            raise StorageError("資料夾選擇視窗已經開啟")
        try:
            return {"path": self._ask("--pick-folder", timeout=None).get("path", "")}
        finally:
            self._picking.release()

    def check(self, path: str) -> dict:
        path = path.strip()
        if not path:
            raise StorageError("請輸入完整的資料夾路徑")
        data = self._ask(f"--probe-storage={path}")
        return {"path": data["path"], "free": data.get("free", 0), "unchanged": Path(data["path"]) == self.root}

    def move(self, path: str, busy: Callable[[], bool]) -> dict:
        target = self.check(path)
        if target["unchanged"]:
            raise StorageError("檔案已經存放在這個位置")
        guard = machine.active_guard()
        if busy() or (guard is not None and guard.busy()):
            raise StorageError("還有工作正在進行，請等完成或取消後再搬移")
        with self._lock:
            if self._moving:
                raise StorageError("已經在準備搬移")
            request = self.home / "state" / REQUEST
            temp = request.with_suffix(".tmp")
            temp.write_text(json.dumps({"target": target["path"]}, ensure_ascii=False), encoding="utf-8")
            replace_file(temp, request)
            self._moving = True
        # Leave time for the response to reach the page.
        timer = threading.Timer(0.5, self.restart)
        timer.daemon = True
        timer.start()
        return {"path": target["path"], "restarting": True}


current: Optional[Storage] = None
