"""Install from a local release folder through the native launcher, cutting one download midway.

<python> packaging/install_check.py <launcher> <release dir> <empty target dir> [--runtime cpu] [--storage <dir>]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import sys
import urllib.request
import subprocess
import threading
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_components import chosen, find, installed_models, kind_of, models_for  # noqa: E402
from smoke_test import enter  # noqa: E402


class Handler(http.server.SimpleHTTPRequestHandler):
    cut = False
    resumed = False
    minimum = 20 << 20

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            return self.send_error(404)
        size, start = path.stat().st_size, 0
        match = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range", ""))
        if match:
            start = int(match.group(1))
            Handler.resumed = True
        self.send_response(206 if match else 200)
        self.send_header("Content-Length", str(size - start))
        if match:
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.end_headers()
        with path.open("rb") as source:
            source.seek(start)
            if not Handler.cut and size == Handler.minimum:
                Handler.cut = True
                self.wfile.write(source.read(size // 3))
                return
            shutil.copyfileobj(source, self.wfile, 1 << 20)


def call(link: str, path: str, data=None):
    link = link.strip()
    assert "/desktop/enter" in link, "application did not start"
    request = urllib.request.Request(link.split("/desktop/enter")[0] + path,
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"Authorization": f"Bearer {enter(link)}",
                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("launcher", "release", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--runtime", default="")
    parser.add_argument("--storage", type=Path, help="install here, then move through the settings API")
    args = parser.parse_args()
    manifest = json.loads((args.release / "manifest.json").read_text(encoding="utf-8"))
    platform = "windows-x64" if sys.platform == "win32" else "linux-x64"
    args.target.mkdir(parents=True)
    exe = args.target / args.launcher.name
    shutil.copy(args.launcher, exe)
    os.chmod(exe, 0o755)
    kind = args.runtime
    if not kind:
        kind = "cpu"
        if find(manifest, "runtime-cuda", platform):
            report = subprocess.run([str(exe.resolve()), "--check"], capture_output=True, timeout=90,
                                    stdin=subprocess.DEVNULL, encoding="utf-8", check=True)
            kind = json.loads(report.stdout)["assessment"]["runtime"].removeprefix("runtime-")
    # Only a file this installation downloads can be cut.
    Handler.minimum = max((args.release / part).stat().st_size for c in chosen(manifest, kind, platform)
                          for part in c.get("parts", []))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(args.release)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # No --yes: an unattended start downloads on its own.
    command = [str(exe.resolve()), "--headless", "--source", f"http://127.0.0.1:{server.server_port}"]
    if args.runtime:
        command += ["--runtime", args.runtime]
    if args.storage:
        command += ["--storage", str(args.storage.resolve())]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
    line = proc.stdout.readline()
    try:
        assert "/desktop/enter" in line, "installed application did not start"
        served = call(line, "/api/health").get("version")
        assert served == manifest["version"], f"application reports {served}, manifest says {manifest['version']}"
        current = json.loads((args.target / "state" / "current.json").read_text())
        models = models_for(manifest, kind_of(current["runtime"]), platform)
        assert models, "no models component for this runtime"
        home = args.storage.resolve() if args.storage else args.target
        assert installed_models(home) == models["sha256"], f"{models['name']} was not installed"
        for d in models.get("downloads") or []:
            if d["format"] == "file":
                path = home / "models" / d["dest"]
                assert path.is_file() and path.stat().st_size == d["size"], f"{d['dest']} was not installed"
        runtime = home / "components" / "runtime" / current["runtime"]
        site = runtime / ("Lib/site-packages" if sys.platform == "win32" else "lib/python3.11/site-packages")
        if kind_of(current["runtime"]) == "cpu":
            assert not (site / "torch").exists(), "the CPU runtime contains PyTorch"
        if args.storage:
            first = args.storage.resolve()
            second = first.with_name(first.name + "-moved")
            (first / "userdata" / "output" / "marker.txt").write_text("kept")
            call(line, "/api/desktop/storage", {"path": str(second)})
            status = call(proc.stdout.readline(), "/api/desktop/storage")
            assert Path(status["path"]) == second, status
            assert (second / "userdata" / "output" / "marker.txt").read_text() == "kept"
            assert not first.exists() and not (args.target / "components").exists()
            print("moved to", second)
    finally:
        proc.terminate()
        proc.wait(30)
    assert Handler.cut and Handler.resumed, "download was not resumed"
    print("installed", current, "with", models["name"], models["id"])
    print("INSTALL OK")


if __name__ == "__main__":
    main()
