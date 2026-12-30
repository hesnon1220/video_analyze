"""Check startup, single instance and cleanup of the native launcher. Standard library only.

<bundled python> -I -B -X utf8 packaging/launcher_check.py <AutoAMV dir> <media dir>
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test import WINDOWS, Client, enter, multipart  # noqa: E402


IGNORE: set[int] = set()


def processes(home: Path) -> list[tuple[int, str]]:
    found = []
    if WINDOWS:
        script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process | "
                  "ForEach-Object { \"$($_.ProcessId)`t$($_.ExecutablePath)\" }")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                             encoding="utf-8", errors="replace").stdout
        rows = [line.split("\t", 1) for line in out.splitlines() if "\t" in line]
    else:
        rows = []
        for entry in Path("/proc").glob("[0-9]*"):
            try:
                rows.append((entry.name, os.readlink(entry / "exe")))
            except OSError:
                pass
    prefix = os.path.normcase(str(home)) + os.sep
    for pid, exe in rows:
        if int(pid) not in IGNORE and os.path.normcase(exe).startswith(prefix):
            found.append((int(pid), Path(exe).name))
    return found


def assert_clean(home: Path, label: str) -> None:
    for _ in range(15):
        left = processes(home)
        if not left:
            print(f"{label}: no leftover processes", flush=True)
            return
        time.sleep(1)
    raise SystemExit(f"{label}: leftover {left}")


def start(home: Path, log) -> Client:
    client = Client.__new__(Client)
    exe = home / ("AutoAMV.exe" if WINDOWS else "autoamv")
    began = time.time()
    client.proc = subprocess.Popen([str(exe), "--headless", "--source", "http://127.0.0.1:9", "--cpu-threads", "2"], stdout=subprocess.PIPE,
                                   stderr=log, stdin=subprocess.DEVNULL, text=True)
    line = client.proc.stdout.readline().strip()
    if "/desktop/enter" not in line:
        raise SystemExit("launcher did not start the backend")
    print(f"started in {time.time() - began:.1f}s", flush=True)
    client.base, client.token = line.split("/desktop/")[0], enter(line)
    return client


def busy(client: Client, home: Path, media: Path) -> str:
    files = [("videos", p) for p in sorted(media.glob("*.mp4"))] + [("audio", next(media.glob("*.wav")))]
    body, kind = multipart({"use_vocals": "false"}, files)
    job = client.call("/api/jobs", body, kind)["id"]
    time.sleep(8)
    assert client.call(f"/api/jobs/{job}")["status"] == "running"
    return job


def forget(home: Path, job: str) -> None:
    for kind in ("jobs", "exports"):
        shutil.rmtree(home / "userdata" / "output" / kind / job, ignore_errors=True)


def main() -> None:
    home, media = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    exe = str(home / ("AutoAMV.exe" if WINDOWS else "autoamv"))
    IGNORE.update(pid for pid, _ in processes(home))
    with tempfile.TemporaryFile() as log:
        try:
            client = start(home, log)
            env = client.call("/api/desktop/environment")
            assert env["detected"]["hardware"] and env["limits"]["workers"] >= 1
            print("limits", json.dumps(env["limits"], ensure_ascii=False), "problems", env["problems"])
            second = subprocess.run([exe, "--headless"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
            assert second.returncode == 1
            print("second instance refused")

            job = busy(client, home, media)
            client.proc.kill()
            client.proc.wait(20)
            assert_clean(home, "launcher killed")
            forget(home, job)

            client = start(home, log)
            job = busy(client, home, media)
            backend = next(pid for pid, name in processes(home) if name.startswith("python"))
            os.kill(backend, signal.SIGTERM if WINDOWS else signal.SIGKILL)
            assert client.proc.wait(30) == 1
            assert_clean(home, "backend killed")
            forget(home, job)

            if not WINDOWS:
                client = start(home, log)
                client.proc.terminate()
                assert client.proc.wait(20) == 0
                assert_clean(home, "graceful stop")
        except BaseException:
            log.seek(0)
            print(log.read().decode("utf-8", "replace")[-3000:])
            raise
    print("LAUNCHER OK")


if __name__ == "__main__":
    main()
