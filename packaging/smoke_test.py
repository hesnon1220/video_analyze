"""End-to-end check of a built prototype. Standard library only.

<bundled python> packaging/smoke_test.py <AutoAMV dir> <media dir with *.mp4, *.wav, *.lrc> [--rerender]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

WINDOWS = sys.platform == "win32"


def start_command(home: Path, python: Path, boot: Path) -> list[str]:
    native = home / ("AutoAMV.exe" if WINDOWS else "autoamv")
    if native.is_file() and native.read_bytes()[:2] != b"#!":
        # A flat local source keeps a release launcher from updating itself during the test.
        return [str(native), "--source", "http://127.0.0.1:9"]
    return [str(python), "-I", "-B", "-X", "utf8", str(boot)]


def enter(link: str) -> str:
    """Exchange the single-use entry link for the session cookie."""
    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    try:
        urllib.request.build_opener(Stay).open(link, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code == 303:
            return exc.headers["Set-Cookie"].split(";")[0].split("=", 1)[1]
        raise
    raise SystemExit("entry link did not redirect")


def storage_root(home: Path) -> Path:
    places = home / "state" / "locations.json"
    chosen = json.loads(places.read_text(encoding="utf-8")).get("storage") if places.is_file() else None
    return (home / chosen).resolve() if chosen else home


class Client:
    def __init__(self, home: Path, cpu_threads: int = 0):
        ids = json.loads((home / "state" / "current.json").read_text(encoding="utf-8"))
        root = storage_root(home)
        runtime = root / "components" / "runtime" / ids["runtime"]
        python = runtime / ("python.exe" if WINDOWS else "bin/python3")
        boot = root / "components" / "app" / ids["app"] / "boot.py"
        # Hostile host settings that the application must ignore.
        env = {**os.environ, "AUTO_AMV_ENV": "broken", "PYTHONHOME": str(home / "missing"),
               "PYTHONPATH": str(home / "missing")}
        self.log = home.parent / "smoke-backend.log"
        self.err = self.log.open("ab")
        self.proc = subprocess.Popen([*start_command(home, python, boot), "--headless",
                                      "--cpu-threads", str(cpu_threads)], stdout=subprocess.PIPE, stderr=self.err,
                                     stdin=subprocess.DEVNULL, env=env, text=True)
        line = self.proc.stdout.readline().strip()
        if "/desktop/enter?token=" not in line:
            raise SystemExit(f"backend did not start, see {self.log}")
        self.base = line.split("/desktop/enter?token=")[0]
        self.token = enter(line)

    def call(self, path, data=None, kind="application/json", raw=False, auth=True):
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data).encode()
        headers = {"Content-Type": kind}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(self.base + path, data=data, headers=headers)
        with urllib.request.urlopen(request, timeout=300) as response:
            body = response.read()
        return body if raw else json.loads(body)

    def wait(self, job):
        started, last = time.time(), ""
        while time.time() - started < 1800:
            record = self.call(f"/api/jobs/{job}")
            if record.get("message") != last:
                last = record.get("message")
                print(f"  {time.time() - started:6.1f}s {last}", flush=True)
            if record["status"] == "succeeded":
                return record
            if record["status"] in {"failed", "cancelled"}:
                raise SystemExit(f"job failed: {record.get('error')}")
            time.sleep(1)
        raise SystemExit("job timed out")

    def close(self):
        self.proc.terminate()
        self.proc.wait(20)
        self.err.close()


def multipart(fields, files):
    boundary = uuid.uuid4().hex
    body = b""
    for key, value in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    for key, path in files:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"; filename="{path.name}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def snapshot(folder: Path) -> set:
    return {(str(p), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("--rerender", action="store_true", help="re-render the latest job, e.g. after moving")
    parser.add_argument("--cpu-threads", type=int, default=0)
    args = parser.parse_args()
    home = args.home.resolve()
    root = storage_root(home)
    before = snapshot(root / "components")
    client = Client(home, args.cpu_threads)
    try:
        health = client.call("/api/health", auth=False)
        assert health["ffmpeg"], health
        print("capabilities", json.dumps(health["capabilities"], ensure_ascii=False))
        print("limits", json.dumps(client.call("/api/desktop/environment").get("limits"), ensure_ascii=False))
        assert b"<div id=\"root\">" in client.call("/", raw=True, auth=False)
        try:
            client.call("/api/jobs", auth=False)
            raise AssertionError("API accepted a request without a token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        started = time.time()
        if args.rerender:
            job = client.call("/api/jobs")["jobs"][0]["id"]
            client.call(f"/api/jobs/{job}/review")
            client.call(f"/api/jobs/{job}/review/render", {"clips": []})
        else:
            files = [("videos", p) for p in sorted(args.media.glob("*.mp4"))]
            files += [("audio", next(args.media.glob("*.wav"))), ("lyrics", next(args.media.glob("*.lrc")))]
            params = {"render": {"subtitle_output": "burn", "width": 1280, "height": 720, "preset": "veryfast"}}
            body, kind = multipart({"use_vocals": "true", "use_character": "true", "params": json.dumps(params)}, files)
            job = client.call("/api/jobs", body, kind)["id"]
        record = client.wait(job)
        print(f"finished in {time.time() - started:.1f}s")
        print("result", json.dumps(record.get("result"), ensure_ascii=False)[:1500])
        work = root / "userdata" / "output" / "jobs" / job / "work"
        assert (work / "render" / "lyrics.ass").is_file()
        assert "Noto Sans CJK" in (work / "render" / "lyrics.ass").read_text(encoding="utf-8")
        assert list(work.rglob("vocals.wav")), "vocals were not separated"
        plan = json.loads((work / "edit_decision.json").read_text(encoding="utf-8"))
        assert all(Path(c["video_path"]).is_file() and root in Path(c["video_path"]).parents for c in plan["clips"])
        film = home.parent / f"smoke-{'rerender' if args.rerender else 'film'}.mp4"
        film.write_bytes(client.call(f"/api/jobs/{job}/download", raw=True))
        print("film", film, film.stat().st_size)
    finally:
        client.close()
    changed = snapshot(root / "components") ^ before
    assert not changed, f"components were modified: {sorted(changed)[:5]}"
    print("SMOKE OK")


if __name__ == "__main__":
    main()
