"""End-to-end check of automatic updates, rollback and error reporting against a local server.

<python> packaging/update_check.py <server dir> <empty work dir> --launcher <exe> --signer <signrelease>
    --key <test key> [--newer-launcher <exe>] [--reuse <installed AutoAMV dir>]

<server dir> comes from build_release.py. The launchers must be development builds that trust
the test key (AUTOAMV_PUBLIC_KEYS). --newer-launcher is built with a higher
AUTOAMV_LAUNCHER_VERSION. --reuse takes runtime, tools and models from an earlier installation.
Later releases are derived from the given one by changing its version.
"""
from __future__ import annotations

import argparse
import base64
import copy
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_components import chosen, installed_models, models_for, version_key  # noqa: E402
from release_check import EXE, PLATFORM, Session, ok, serve, start, stop  # noqa: E402
from update_feed import KIND, seal_feed, tool  # noqa: E402

INIT = "main/src/auto_amv/__init__.py"


class Host(http.server.SimpleHTTPRequestHandler):
    reports: list[dict] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        Host.reports.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(202)
        self.send_header("Content-Length", "0")
        self.end_headers()


class Releases:
    def __init__(self, source: Path, root: Path, signer: Path, key: Path):
        self.source, self.root, self.signer, self.key = source, root, str(signer), str(key)
        self.pub = tool(self.signer, "pubkey", "-key", self.key).strip()
        self.base = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        self.base["components"] = [c for c in self.base["components"] if c["platform"] in (PLATFORM, "any")]
        self.base.pop("launchers", None)
        self.serial = int(time.time())
        self.report = "off"

    def app(self, manifest: dict) -> dict:
        return next(c for c in manifest["components"] if c["name"] == "app")

    def add(self, version: str, broken: bool = False, launcher: Path | None = None) -> Path:
        folder = self.root / f"v{version}"
        folder.mkdir(parents=True)
        manifest = copy.deepcopy(self.base)
        manifest.update(version=version, notes=f"測試版本 {version}\n第二行")
        app = self.app(manifest)
        target = folder / f"app-{version}.zip"
        with zipfile.ZipFile(self.source / app["parts"][0]) as old, \
                zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as new:
            total = 0
            for info in old.infolist():
                if info.filename.startswith("main/src/auto_amv/__pycache__/"):
                    continue
                body = old.read(info)
                if info.filename == INIT:
                    body = re.sub(rb'__version__ = ".+?"', f'__version__ = "{version}"'.encode(), body)
                if broken and info.filename == "boot.py":
                    body = b"raise RuntimeError('this release is broken on purpose')\n"
                new.writestr(info, body)
                total += len(body)
        app.update(id=version, parts=[target.name], size=target.stat().st_size, installed_size=total,
                   sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        if launcher:
            name = f"launcher-{version}"
            shutil.copyfile(launcher, folder / name)
            manifest["launchers"] = {PLATFORM: {"version": launcher_version(launcher), "file": name,
                                                "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
                                                "size": launcher.stat().st_size}}
        # Local test builds host model files beside the manifest.
        for c in manifest["components"]:
            for d in c.get("downloads") or []:
                if "://" not in d["url"] and not (folder / d["url"]).exists():
                    (folder / d["url"]).parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(self.source / d["url"], folder / d["url"])
                    except OSError:
                        shutil.copyfile(self.source / d["url"], folder / d["url"])
        (folder / "manifest.json").write_bytes(json.dumps(manifest).encode())
        tool(self.signer, "sign", "-key", self.key, folder / "manifest.json")
        return folder

    def offer(self, *versions: str) -> Path:
        self.serial += 1
        path = self.root / "updates" / "updates.json"
        seal_feed(self.signer, self.pub, self.key, {"kind": KIND, "serial": self.serial, "report_url": self.report,
                                                    "releases": [{"version": v} for v in versions]}, path)
        return path


def launcher_version(exe: Path) -> str:
    return subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30,
                          stdin=subprocess.DEVNULL).stdout.strip()


def link_tree(source: Path, target: Path) -> None:
    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.copytree(source, target, symlinks=True, copy_function=link)


class App(Session):
    def __init__(self, exe: Path, log: Path, source: str):
        self.log = log
        self.proc = start(exe, log, "--source", source, "--runtime", "cpu")
        self.enter()

    def enter(self) -> None:
        guard = threading.Timer(900, self.proc.kill)
        guard.start()
        try:
            line = self.proc.stdout.readline().strip()
        finally:
            guard.cancel()
        assert "/desktop/enter" in line, self.log.read_text("utf-8", "replace")[-3000:]
        self.host, _, rest = line.removeprefix("http://").partition("/")
        self.entry, self.cookie = "/" + rest, ""
        status, _, response = self.request(self.entry)
        assert status == 303, status
        self.cookie = response.getheader("Set-Cookie").split(";")[0]

    @property
    def version(self) -> str:
        return self.call("/api/health")["version"]

    def act(self, action: str, data: dict | None = None) -> dict:
        return self.call(f"/api/desktop/updates/{action}", data or {})

    def until(self, test, what: str, seconds: int = 180) -> dict:
        end = time.time() + seconds
        while True:
            status = self.call("/api/desktop/updates")
            if not status["pending"] and test(status):
                return status
            assert time.time() < end, f"timed out waiting for {what}: {status}"
            time.sleep(0.5)

    def state(self, want: str, version: str = "") -> dict:
        return self.until(lambda s: s["state"] == want and (not version or (s["offer"] or {}).get("version") == version),
                          f"{want} {version}")

    def switch(self, action: str, want: str) -> None:
        assert self.act(action)["restarting"]
        self.enter()
        assert self.version == want, f"running {self.version}, expected {want}"


def wait_for(test, what: str, seconds: int = 60):
    end = time.time() + seconds
    while not (found := test()):
        assert time.time() < end, f"timed out waiting for {what}"
        time.sleep(0.5)
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("server", type=Path)
    parser.add_argument("work", type=Path)
    for name in ("launcher", "signer", "key"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--newer-launcher", type=Path)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    # The derived releases must never carry a signature that real installations trust.
    assert args.key.resolve() != (Path.home() / ".autoamv-signing" / "release.key").resolve(), "use a test key"

    (work / "host").mkdir()
    releases = Releases(args.server.resolve(), work / "host", args.signer.resolve(), args.key.resolve())
    needed = releases.base.get("min_launcher", "")
    assert version_key(launcher_version(args.launcher.resolve())) >= version_key(needed), \
        f"--launcher is older than min_launcher {needed}"
    models = models_for(releases.base, "cpu", PLATFORM)
    assert models, "no models-cpu or models component"
    server, url = serve(functools.partial(Host, directory=str(work / "host")))
    v1, v2, v3, v4, v5, v6 = "90.0.0-alpha.1", "90.0.0-alpha.2", "90.0.0-alpha.3", "90.0.0", "90.1.0", "91.0.0"
    for v in (v1, v2, v4, v5, v6):
        releases.add(v, launcher=args.newer_launcher if v == v2 else None)
    releases.add(v3, broken=True)
    releases.offer(v1)

    home = work / "AutoAMV"
    home.mkdir()
    exe = home / EXE
    shutil.copyfile(args.launcher, exe)
    os.chmod(exe, 0o755)
    if args.reuse:
        old = args.reuse.resolve()
        for c in chosen(releases.base, "cpu", PLATFORM):
            if c["name"] == "app":
                continue
            rel = Path("models") if c is models else Path("components", c["name"].split("-")[0], c["id"])
            marker = old / rel / ".installed"
            if marker.is_file() and marker.read_text() == c["sha256"]:
                link_tree(old / rel, home / rel)
    log, source = work / "run.log", f"{url}/v{v1}"
    apps = home / "components" / "app"
    kept = home / "userdata" / "output" / "update-check.json"

    sys.stdout.reconfigure(line_buffering=True)
    print("install")
    app = App(exe, log, source)
    try:
        assert app.version == v1
        assert installed_models(home) == models["sha256"], f"{models['name']} was not installed"
        status = app.state("idle")
        assert status["supported"] and status["mode"] == "auto" and status["prerelease"]
        assert not app.call("/api/error-reports")["configured"]
        kept.write_text('{"kept": true}')
        ok(f"{v1} installed, no update, reporting off")

        print("forged list")
        feed = releases.offer(v1, v2)
        good = feed.read_bytes()
        envelope = json.loads(good)
        envelope["signature"] = base64.b64encode(bytes(64)).decode()
        feed.write_text(json.dumps(envelope))
        app.act("check")
        assert "簽章" in app.state("error")["error"]
        assert not (apps / v2).exists()
        feed.write_bytes(good)
        ok("refused")

        print("automatic update")
        releases.report = f"{url}/errors"
        releases.offer(v1, v2)
        app.act("check")
        status = app.state("ready", v2)
        assert status["applies_on_start"] and "第二行" in status["offer"]["notes"]
        assert app.version == v1
        ok("downloaded in the background")
        wait_for(lambda: app.call("/api/error-reports")["configured"], "report address")
        app.call("/api/error-reports/client", {"kind": "CheckError", "message": "update check", "page": "home"})
        wait_for(lambda: any(r["kind"] == "CheckError" for r in Host.reports), "error report")
        ok("report address from the signed list is used")
    finally:
        stop(app.proc)

    before = launcher_version(exe)
    app = App(exe, log, source)
    try:
        assert app.version == v2 and kept.is_file()
        status = app.state("idle")
        assert status["notice"]["kind"] == "updated" and status["previous"] == v1 and status["can_rollback"]
        assert not (home / "state" / "update-journal.json").exists()
        ok(f"{v2} applied on the next start")
        if args.newer_launcher:
            assert launcher_version(exe) == status["launcher"] == launcher_version(args.newer_launcher) != before
            ok(f"launcher replaced itself: {before} -> {status['launcher']}")
        app.act("dismiss")

        print("broken release")
        releases.offer(v1, v2, v3)
        app.act("check")
        app.state("ready", v3)
        app.switch("apply", v2)
        status = app.state("available", v3)
        assert status["notice"]["kind"] == "failed" and status["offer"]["skipped"] and status["previous"] == v1
        assert kept.is_file() and (home / "userdata" / "logs" / "update-failed.log").is_file()
        wait_for(lambda: any(r["source"] != "frontend" for r in Host.reports), "crash report")
        ok(f"returned to {v2}, skipped {v3} and reported the failure")

        print("manual rollback")
        app.switch("rollback", v1)
        status = app.state("available", v3)
        assert status["paused"] and status["paused_major"] == 90 and not status["previous"]
        assert status["notice"]["kind"] == "rolledback" and kept.is_file()
        assert installed_models(home) == models["sha256"]
        ok(f"back on {v1}, automatic updates paused")

        print("notify only")
        releases.offer(v1, v2)
        app.act("mode", {"mode": "notify"})
        app.state("available", v2)
        app.act("resume")
        app.until(lambda s: not s["paused"] and s["state"] == "available" and s["offer"]["version"] == v2, "resume")
        assert not (apps / v2).exists()
        app.act("download")
        assert app.state("ready", v2)["applies_on_start"]
        app.switch("apply", v2)
        ok("downloaded only when asked, then applied")

        print("cleanup")
        app.state("idle")
        app.act("clean")
        app.until(lambda s: not s["previous"], "cleanup")
        assert not (apps / v1).exists()
        ok("previous version removed")

        print("stable releases")
        releases.offer(v2, v4)
        app.act("mode", {"mode": "auto"})
        app.state("ready", v4)  # prereleases move on to the stable release
        app.switch("apply", v4)
        app.state("idle")
        releases.offer(v4, v5, "92.0.0-beta.1")
        app.act("check")
        status = app.state("available", v5)
        assert not status["offer"]["automatic"] and not status["prerelease"]
        ok(f"{v5} waits for the user and prereleases are ignored")
        releases.offer(v4, v5, v6)
        app.act("check")
        app.state("ready", v6)
        app.switch("apply", v6)
        ok(f"new major version {v6} downloaded automatically")

        app.state("idle")
        releases.report = "off"
        releases.offer(v6)
        app.act("check")
        wait_for(lambda: not app.call("/api/error-reports")["configured"], "reporting off")
        ok("reporting switched off through the signed list")
    finally:
        stop(app.proc)
        server.shutdown()
    print("UPDATE CHECK OK")


if __name__ == "__main__":
    main()
