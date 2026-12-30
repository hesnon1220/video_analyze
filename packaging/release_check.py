"""Acceptance checks for a signed release before it is uploaded.

<python> packaging/release_check.py <assets dir> <empty work dir> [--runtime cpu] [--skip-upstream]

Covers checksums, upstream and model links, signature checks, an interrupted install, a model download
by the installed app, local access
control, startup and the LLM connection test. The installed app stays in <work dir>/app.
"""
from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import http.client
import http.server
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_prototype import MODEL_BASE_URL, catalog_files, use_certifi, wheel_project  # noqa: E402
from pack_components import KINDS, find, installed_models, models_for, models_problems, version_key  # noqa: E402

WINDOWS = sys.platform == "win32"
PLATFORM = "windows-x64" if WINDOWS else "linux-x64"
EXE = "AutoAMV.exe" if WINDOWS else "autoamv"
FAKE_KEY = "release-check-key-0000"
CATALOG = "main/src/auto_amv/pipeline/model_catalog.json"


def ok(text: str) -> None:
    print("  ok ", text, flush=True)


def serve(handler) -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def serve_files(folder: Path):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    return serve(functools.partial(Quiet, directory=str(folder)))


class FakeLLM(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        good = self.headers.get("Authorization") == f"Bearer {FAKE_KEY}"
        body = json.dumps({"data": [{"id": "check-model"}]} if good else {"error": "denied"}).encode()
        self.send_response(200 if good else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def check_assets(assets: Path) -> dict:
    print("release files")
    listed = {}
    for line in (assets / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    assert set(listed) == {p.name for p in assets.iterdir()} - {"SHA256SUMS"}, "SHA256SUMS is incomplete"
    for name, digest in listed.items():
        assert hashlib.sha256((assets / name).read_bytes()).hexdigest() == digest, name
    ok(f"{len(listed)} checksums")
    return json.loads((assets / "manifest.json").read_text(encoding="utf-8"))


def packaged_catalog(assets: Path, manifest: dict) -> dict | None:
    parts = find(manifest, "app", PLATFORM).get("parts") or []
    if len(parts) != 1:
        return None
    with zipfile.ZipFile(assets / parts[0]) as app:
        if CATALOG not in app.namelist():
            return None
        return json.loads(app.read(CATALOG).decode("utf-8"))


def model_links(catalog: dict) -> dict[str, int]:
    """Every file in the catalog, including those the app downloads on first use."""
    links = {}
    for entry in catalog.values():
        for group in ("torch", "onnx", "shared"):
            for item in entry.get(group) or []:
                url = item.get("url") or f"{MODEL_BASE_URL}/{item['release']}/{item['file']}"
                links[url] = item["size"]
    return links


def check_contents(assets: Path, manifest: dict) -> None:
    """The CPU runtime has no PyTorch, and each model set holds what the packaged catalog asks for."""
    cpu = find(manifest, "runtime-cpu", PLATFORM)
    for d in (cpu or {}).get("downloads") or []:
        assert d["format"] != "wheel" or wheel_project(d["url"]) != "torch", "the CPU runtime contains PyTorch"
    catalog = packaged_catalog(assets, manifest)
    if catalog is None:
        return
    for kind in KINDS:
        models = find(manifest, f"models-{kind}", PLATFORM)
        if not models or "downloads" not in models:
            continue
        offered = {d.get("dest"): (d["sha256"], d["size"]) for d in models["downloads"]}
        wanted = catalog_files(catalog, kind)
        for item in wanted:
            assert offered.get(item["file"]) == (item["sha256"], item["size"]), \
                f"{models['name']} lacks {item['file']}"
        ok(f"{models['name']} holds the {len(wanted)} files the catalog installs")


def check_models(manifest: dict, runtime: str) -> dict:
    problems = models_problems(manifest)
    assert not problems, "\n".join(problems)
    models = models_for(manifest, runtime, PLATFORM)
    assert models, f"no models for the {runtime} runtime"
    ok(f"{runtime} runtime uses {models['name']} {models['id']}")
    return models


def check_upstream(manifest: dict, extra: dict[str, int] | None = None) -> None:
    print("upstream links")
    links = {d["url"]: d["size"] for c in manifest["components"] for d in c.get("downloads", []) if "://" in d["url"]}
    links.update(extra or {})

    def probe(item):
        url, size = item
        problem = ""
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "auto-amv-check",
                                                               "Accept-Encoding": "identity"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    total = (response.headers.get("Content-Range") or "").rpartition("/")[2] \
                        or response.headers.get("Content-Length")
                if total and total.isdigit() and int(total) != size:
                    return f"{url}: size {total}, expected {size}"
                return ""
            except OSError as exc:
                problem = f"{url}: {exc}"
                time.sleep(2 * (attempt + 1))
        return problem

    with ThreadPoolExecutor(8) as pool:
        problems = [p for p in pool.map(probe, links.items()) if p]
    assert not problems, "\n".join(problems)
    ok(f"{len(links)} links reachable")


def unpack(assets: Path, target: Path, version: str) -> Path:
    if WINDOWS:
        with zipfile.ZipFile(assets / f"AutoAMV-{PLATFORM}.zip") as archive:
            archive.extractall(target)
    else:
        with tarfile.open(assets / f"AutoAMV-{PLATFORM}.tar.gz") as archive:
            archive.extractall(target)
    home = target / "AutoAMV"
    assert sorted(p.name for p in home.iterdir()) == sorted([EXE, "LICENSE.txt", "README.txt"])
    assert version in (home / "README.txt").read_text(encoding="utf-8")
    return home


def run(exe: Path, *args: str, timeout: int = 90) -> tuple[int, str]:
    done = subprocess.run([str(exe), "--headless", *args], capture_output=True, stdin=subprocess.DEVNULL,
                          timeout=timeout, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout + done.stderr


def check_rejections(exe: Path, assets: Path, work: Path) -> None:
    print("signature and source checks")
    for args, expected in ((["--selftest", "x.js"], "not defined"), (["--min-free-gb", "0"], "not defined"),
                           (["--source", "https://example.com"], "不能變更下載來源")):
        code, out = run(exe, *args)
        assert code == 1 and expected in out, out
    ok("development options refused")

    code, out = run(exe, "--source", "http://127.0.0.1:9")
    assert code == 1 and "無法連線" in out, out
    ok("unreachable source reported")

    body = (assets / "manifest.json").read_bytes()
    sig = (assets / "manifest.json.sig").read_bytes()
    cases = {"missing signature": (body, None, "404"),
             "changed manifest": (body + b" ", sig, "簽章不正確"),
             "forged signature": (body, base64.b64encode(bytes(64)), "簽章不正確")}
    for index, (name, (manifest, signature, expected)) in enumerate(cases.items()):
        folder = work / f"bad{index}"
        folder.mkdir()
        (folder / "manifest.json").write_bytes(manifest)
        if signature is not None:
            (folder / "manifest.json.sig").write_bytes(signature)
        server, url = serve_files(folder)
        code, out = run(exe, "--source", url)
        server.shutdown()
        assert code == 1 and expected in out, out
        assert not (exe.parent / "components").exists()
        ok(f"{name} refused")


def start(exe: Path, log: Path, *args: str) -> subprocess.Popen:
    with log.open("ab") as err:
        return subprocess.Popen([str(exe), "--headless", *args], stdout=subprocess.PIPE, stderr=err,
                                stdin=subprocess.DEVNULL, text=True)


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    proc.wait(30)


def check_install(exe: Path, assets: Path, work: Path, runtime: str, version: str, models: dict) -> None:
    print("install")
    server, url = serve_files(assets)
    log = work / "install.log"
    args = ["--source", url, "--runtime", runtime]
    proc = start(exe, log, *args)
    deadline = time.time() + 300
    while True:
        records = list((exe.parent / "components" / "runtime").glob("*.staging/.assembly"))
        try:
            done = json.loads(records[0].read_text())["done"] if records else 0
        except (OSError, ValueError):
            done = 0
        if done >= 5:
            break
        assert proc.poll() is None and time.time() < deadline, log.read_text("utf-8", "replace")[-2000:]
        time.sleep(0.5)
    proc.kill()
    proc.wait(30)
    assert not (exe.parent / "state" / "current.json").exists()
    ok(f"interrupted after {done} files")

    began = time.time()
    proc = start(exe, log, *args)
    line = proc.stdout.readline()
    stop(proc)
    server.shutdown()
    assert "/desktop/enter" in line, log.read_text("utf-8", "replace")[-2000:]
    current = json.loads((exe.parent / "state" / "current.json").read_text())
    assert current["app"] == version and current["runtime"].startswith(runtime), current
    assert installed_models(exe.parent) == models["sha256"], f"{models['name']} was not installed"
    assert not (exe.parent / "updates").exists(), "download leftovers"
    assert not list((exe.parent / "components").rglob("*.staging"))
    ok(f"resumed and finished in {time.time() - began:.0f}s: {current}")


class Session:
    def __init__(self, exe: Path, log: Path, source: str = "http://127.0.0.1:9"):
        # By default the source is unreachable: an installed app must start without it.
        self.proc = start(exe, log, "--source", source)
        line = self.proc.stdout.readline().strip()
        assert "/desktop/enter" in line, log.read_text("utf-8", "replace")[-2000:]
        self.host, _, rest = line.removeprefix("http://").partition("/")
        self.entry = "/" + rest
        self.cookie = ""

    def request(self, path, data=None, headers=None, auth=True):
        conn = http.client.HTTPConnection(self.host, timeout=60)
        sent = dict(headers or {})
        if auth and self.cookie:
            sent["Cookie"] = self.cookie
        body = None
        if data is not None:
            body = json.dumps(data)
            sent["Content-Type"] = "application/json"
        conn.request("GET" if body is None else "POST", path, body, sent)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        kind = response.getheader("Content-Type", "")
        return response.status, (json.loads(raw) if "json" in kind and raw else raw), response

    def call(self, path, data=None):
        status, body, _ = self.request(path, data)
        assert status == 200, (path, status, body)
        return body


def check_access(s: Session) -> None:
    print("access control")
    assert s.call("/api/session") == {"auth_required": True, "authenticated": False}
    for path in ("/api/jobs", "/api/settings", "/api/desktop/storage", "/api/desktop/environment",
                 "/api/desktop/updates"):
        assert s.request(path)[0] == 401, path
    assert s.request("/api/jobs", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert s.request("/api/login", {"token": "wrong"})[0] == 401
    assert s.request("/desktop/enter?token=wrong")[0] == 401
    ok("requests without valid credentials refused")

    status, _, response = s.request(s.entry)
    cookie = response.getheader("Set-Cookie", "")
    assert status == 303 and "httponly" in cookie.lower() and "samesite=strict" in cookie.lower(), status
    s.cookie = cookie.split(";")[0]
    assert s.request(s.entry, auth=False)[0] == 401
    assert s.call("/api/session")["authenticated"] is True
    s.call("/api/jobs")
    ok("one-time entry link opens a session")

    assert s.request("/api/jobs", headers={"Origin": "https://evil.example"})[0] == 403
    assert s.request("/api/jobs", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert s.request("/api/jobs", headers={"Host": "evil.example"})[0] == 400
    assert s.request("/docs")[0] == 404
    ok("foreign origins and hosts refused")


def check_startup(s: Session, exe: Path, version: str) -> None:
    print("startup")
    health = s.call("/api/health")
    assert health["version"] == version and health["ffmpeg"], health
    environment = s.call("/api/desktop/environment")
    assert not environment.get("problems"), environment["problems"]
    assert s.call("/api/desktop/storage")["can_change"]
    assert not s.call("/api/error-reports")["configured"], "error reporting is built into the launcher"
    assert b'name="autoamv-desktop"' in s.call("/")
    ok(f"version {version}, components healthy, no built-in report address")
    code, _ = run(exe)
    assert code == 1 and s.proc.poll() is None
    ok("second instance refused")


def check_llm(s: Session) -> None:
    print("LLM connection")
    server, url = serve_llm()
    test = lambda **kw: s.call("/api/settings/llm/test", {"base_url": url, "model": "check-model", **kw})
    assert not test()["ok"]
    ok("missing key reported")
    assert test(api_key="wrong-key")["detail"] == "API Key 未通過驗證"
    ok("wrong key reported")
    assert test(base_url="http://127.0.0.1:9/v1", api_key=FAKE_KEY)["detail"] == "無法連到 LLM 服務"
    ok("unreachable service reported")
    assert not test(base_url="http://example.com/v1", api_key=FAKE_KEY)["ok"]
    ok("plain HTTP to a remote host refused")
    assert test(api_key=FAKE_KEY)["ok"]
    ok("valid key connects")

    saved = s.call("/api/settings", {"llm": {"base_url": url, "model": "check-model", "api_key": FAKE_KEY,
                                             "director_mode": "llm_mcp"}})
    assert saved["llm"]["api_key_set"] and FAKE_KEY not in json.dumps(saved)
    assert FAKE_KEY not in json.dumps(s.call("/api/settings"))
    assert s.call("/api/health")["capabilities"]["llm"]
    assert test()["ok"]
    ok("saved key enables LLM and is never returned")
    s.call("/api/settings/reset", {})
    assert not s.call("/api/health")["capabilities"]["llm"]
    ok("reset disables LLM")
    server.shutdown()


# Runs inside the installed runtime, in the same isolated environment as the backend.
MODEL_PROBE = """
import logging, os, sys
from pathlib import Path
from urllib.parse import urlsplit
home, target = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
from auto_amv.desktop import launcher
layout = launcher.load_layout(home)
launcher.prepare_folders(layout)
launcher.enter_environment(layout, dict(os.environ))
from auto_amv.pipeline import inference
logging.basicConfig(level=logging.INFO)
smallest = {}
for name, entry in inference.load_catalog().items():
    if entry.get("install"):
        continue
    for spec in inference.bundle(name).files:
        host = urlsplit(inference.download_url(spec)).hostname
        if host not in smallest or spec.size < smallest[host].size:
            smallest[host] = spec
for spec in smallest.values():
    if inference.ensure_model(spec, [target], lambda: target) is None:
        sys.exit(f"the app could not download {spec.filename}")
    print("fetched", spec.filename)
"""


def check_model_download(home: Path, work: Path) -> None:
    """The app's own downloader reaches each host of the models fetched on first use."""
    print("model download")
    current = json.loads((home / "state" / "current.json").read_text())
    runtime = home / "components" / "runtime" / current["runtime"]
    python = runtime / ("python.exe" if WINDOWS else "bin/python3")
    source = home / "components" / "app" / current["app"] / "main" / "src"
    if not (source / "auto_amv" / "pipeline" / "model_catalog.json").is_file():
        return
    target = work / "models"
    done = subprocess.run([str(python), "-I", "-B", "-X", "utf8", "-c", MODEL_PROBE, str(home), str(target),
                           str(source)], capture_output=True, stdin=subprocess.DEVNULL, timeout=600,
                          encoding="utf-8", errors="replace")
    assert done.returncode == 0, (done.stdout + done.stderr)[-2000:]
    shutil.rmtree(target, ignore_errors=True)
    ok("app downloaded " + (", ".join(line.split(" ", 1)[1] for line in done.stdout.splitlines()
                                      if line.startswith("fetched ")) or "nothing (no on-demand models)"))


def check_window(home: Path, version: str) -> None:
    """Electron must load the window code that ships with the application."""
    current = json.loads((home / "state" / "current.json").read_text())
    shell = home / "components" / "tools" / current["tools"] / "shell"
    assert (shell / "resources" / "default_app.asar").is_file(), "Electron cannot start without its resources"
    if WINDOWS:
        # Without an address the window code exits with 2 before opening anything.
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("AUTOAMV_", "ELECTRON_"))}
        done = subprocess.run([str(shell / "electron.exe"), str(home / "components" / "app" / version / "shell")],
                              env=env, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        assert done.returncode == 2, f"window code did not load: exit {done.returncode}"
    ok("window code can be loaded")


def check_updates(exe: Path, work: Path, manifest: dict) -> None:
    print("updates")
    version = manifest["version"]
    entry = manifest["launchers"][PLATFORM]
    assert hashlib.sha256(exe.read_bytes()).hexdigest() == entry["sha256"], "launcher differs from the manifest"
    done = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30,
                          stdin=subprocess.DEVNULL)
    assert done.stdout.strip() == entry["version"], done.stdout
    assert version_key(entry["version"]) >= version_key(manifest.get("min_launcher", "")), "launcher too old"
    assert (exe.parent / "components" / "app" / version / "shell" / "package.json").is_file()
    ok(f"launcher {entry['version']} matches the manifest")
    check_window(exe.parent, version)

    s = Session(exe, work / "run.log", f"http://127.0.0.1:9/v{version}")
    try:
        s.cookie = s.request(s.entry)[2].getheader("Set-Cookie").split(";")[0]
        deadline = time.time() + 60
        while (status := s.call("/api/desktop/updates"))["state"] == "checking":
            assert time.time() < deadline, status
            time.sleep(0.5)
        assert status["supported"] and status["current"] == version and status["mode"] == "auto", status
        assert status["state"] == "error" and s.proc.poll() is None, status
        assert s.request("/api/desktop/updates/apply", {})[0] == 409
        assert s.call("/api/desktop/updates/mode", {"mode": "notify"})["mode"] == "notify"
        s.call("/api/desktop/updates/mode", {"mode": "auto"})
        ok("update checks run and an unreachable source is harmless")
    finally:
        stop(s.proc)


def serve_llm():
    server, url = serve(FakeLLM)
    return server, url + "/v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--runtime", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip-upstream", action="store_true")
    args = parser.parse_args()
    use_certifi()
    assets, work = args.assets.resolve(), args.work.resolve()
    work.mkdir(parents=True)

    manifest = check_assets(assets)
    version = manifest["version"]
    models = check_models(manifest, args.runtime)
    check_contents(assets, manifest)
    if not args.skip_upstream:
        check_upstream(manifest, model_links(packaged_catalog(assets, manifest) or {}))
    exe = unpack(assets, work / "app", version) / EXE
    os.chmod(exe, 0o755)
    check_rejections(exe, assets, work)
    check_install(exe, assets, work, args.runtime, version, models)
    check_model_download(exe.parent, work)

    s = Session(exe, work / "run.log")
    try:
        check_access(s)
        check_startup(s, exe, version)
        check_llm(s)
    finally:
        stop(s.proc)
    again = Session(exe, work / "run.log")
    try:
        again.cookie = s.cookie
        assert again.request("/api/jobs")[0] == 401
        ok("session ends with the app")
    finally:
        stop(again.proc)
    check_updates(exe, work, manifest)
    print("RELEASE CHECK OK")


if __name__ == "__main__":
    main()
