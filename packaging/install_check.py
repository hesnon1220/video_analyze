"""Install from a local release folder through the native launcher, cutting one download midway.

<python> packaging/install_check.py <launcher> <release dir> <empty target dir> [--runtime cpu]
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    cut = False
    resumed = False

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
            if not Handler.cut and size > 20 << 20:
                Handler.cut = True
                self.wfile.write(source.read(8 << 20))
                return
            shutil.copyfileobj(source, self.wfile, 1 << 20)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("launcher", "release", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--runtime", default="")
    args = parser.parse_args()
    args.target.mkdir(parents=True)
    exe = args.target / args.launcher.name
    shutil.copy(args.launcher, exe)
    os.chmod(exe, 0o755)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(args.release)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    command = [str(exe.resolve()), "--headless", "--yes", "--source", f"http://127.0.0.1:{server.server_port}"]
    if args.runtime:
        command += ["--runtime", args.runtime]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
    line = proc.stdout.readline()
    proc.terminate()
    proc.wait(30)
    assert "/desktop/enter" in line, "installed application did not start"
    assert Handler.cut and Handler.resumed, "download was not resumed"
    print("installed", json.loads((args.target / "state" / "current.json").read_text()))
    print("INSTALL OK")


if __name__ == "__main__":
    main()
