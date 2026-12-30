"""Maintain the signed list of releases that installed apps read to find updates.

python packaging/update_feed.py show --signer <signrelease>
python packaging/update_feed.py add v4.0.0-alpha.3 --signer <signrelease> [--publish]
python packaging/update_feed.py remove v4.0.0-alpha.3 --signer <signrelease> [--publish]
python packaging/update_feed.py report https://example.com/errors --signer <signrelease> [--publish]
python packaging/update_feed.py report off --signer <signrelease> [--publish]

The list is updates.json in the GitHub release tagged "updates". Without --publish the new
list is only written to --out. Add a version after its own release has been published.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prototype as proto  # noqa: E402
from build_release import REPO_SLUG, public_keys  # noqa: E402

KIND = "autoamv-updates"
TAG, NAME = "updates", "updates.json"
VERSION = re.compile(r"(\d{1,6})\.(\d{1,6})\.(\d{1,6})(?:-([0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*))?")


def version_of(text: str) -> str:
    version = text.removeprefix("v")
    if not VERSION.fullmatch(version) or len(version) > 40:
        raise SystemExit(f"not a version: {text}")
    return version


def order(version: str):
    *numbers, pre = VERSION.fullmatch(version).groups()
    parts = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in (pre or "").split(".")]
    return (*map(int, numbers), pre is None, parts if pre else [])


def check_report(url: str) -> str:
    if url == "off":
        return url
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or re.search(r"\s", url):
        raise SystemExit("the report address must be an https:// URL or 'off'")
    return url


def fetch(url: str) -> bytes | None:
    request = urllib.request.Request(url, headers={"User-Agent": "auto-amv-build", "Cache-Control": "no-cache"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read(4 << 20)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def tool(*args: str) -> str:
    done = subprocess.run([str(a) for a in args], capture_output=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"{Path(str(args[0])).name} {args[1]} failed: {done.stderr.strip()}")
    return done.stdout


def open_feed(signer: str, keys: str, path: Path) -> dict:
    feed = json.loads(tool(signer, "open", "-pub", keys, path))
    if feed.get("kind") != KIND:
        raise SystemExit(f"{path} is not an update list")
    return feed


def seal_feed(signer: str, keys: str, key: str, feed: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        plain, sealed = Path(temp) / "plain.json", Path(temp) / NAME
        plain.write_bytes(json.dumps(feed).encode())
        tool(signer, "seal", *(["-key", key] if key else []), plain, sealed)
        if open_feed(signer, keys, sealed) != feed:
            raise SystemExit("the signed list does not match")
        out.write_bytes(sealed.read_bytes())


def change(feed: dict, action: str, value: str) -> dict:
    versions = {r["version"] for r in feed.get("releases", [])}
    report = feed.get("report_url", "")
    if action == "add":
        versions.add(version_of(value))
    elif action == "remove":
        if version_of(value) not in versions:
            raise SystemExit(f"{value} is not in the list")
        versions.remove(version_of(value))
    else:
        report = check_report(value)
    # Clients refuse a list older than one they have seen.
    new = {"kind": KIND, "serial": max(int(time.time()), feed.get("serial", 0) + 1),
           "releases": [{"version": v} for v in sorted(versions, key=order)]}
    if report:
        new["report_url"] = report
    return new


def publish(repo: str, out: Path) -> None:
    if subprocess.run(["gh", "release", "view", TAG, "-R", repo], capture_output=True).returncode:
        tool("gh", "release", "create", TAG, out, "-R", repo, "--prerelease", "--latest=false",
             "--title", "更新清單", "--notes", "程式用來檢查更新的簽署清單，請勿刪除。下載程式請到其他版本。")
    else:
        tool("gh", "release", "upload", TAG, out, "-R", repo, "--clobber")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["show", "add", "remove", "report"])
    parser.add_argument("value", nargs="?", default="")
    parser.add_argument("--signer", type=Path, required=True)
    parser.add_argument("--key", type=Path, help="private key; defaults to ~/.autoamv-signing/release.key")
    parser.add_argument("--pub", default="", help="trusted keys; defaults to release-keys.txt")
    parser.add_argument("--repo", default=REPO_SLUG)
    parser.add_argument("--base", type=Path, help="start from this local list instead of the published one")
    parser.add_argument("--out", type=Path, default=Path(NAME))
    parser.add_argument("--publish", action="store_true", help="upload the new list to GitHub")
    args = parser.parse_args()
    if (args.action == "show") == bool(args.value):
        parser.error("give one value for add, remove or report")
    if args.out.name != NAME:
        parser.error(f"--out must end in {NAME}")
    proto.use_certifi()
    signer, keys = str(args.signer.resolve()), args.pub or ",".join(public_keys())
    root = f"https://github.com/{args.repo}/releases/download"

    if args.base:
        feed = open_feed(signer, keys, args.base)
    else:
        body = fetch(f"{root}/{TAG}/{NAME}")
        feed = {}
        if body is not None:
            with tempfile.TemporaryDirectory() as temp:
                (Path(temp) / NAME).write_bytes(body)
                feed = open_feed(signer, keys, Path(temp) / NAME)
        elif args.publish and not subprocess.run(["gh", "release", "view", TAG, "-R", args.repo],
                                                 capture_output=True).returncode:
            # Starting over would drop every listed version.
            raise SystemExit(f"release '{TAG}' exists but {NAME} is missing; pass --base with the last list")
    if args.action == "show":
        print(json.dumps(feed, indent=1) if feed else "no update list published")
        return

    new = change(feed, args.action, args.value)
    if args.action == "add" and args.publish:
        version = version_of(args.value)
        manifest = fetch(f"{root}/v{version}/manifest.json")
        if manifest is None or json.loads(manifest).get("version") != version:
            raise SystemExit(f"publish release v{version} first")
    seal_feed(signer, keys, str(args.key.resolve()) if args.key else "", new, args.out)
    print(json.dumps(new, indent=1))
    if args.publish:
        publish(args.repo, args.out)
        print(f"published {root}/{TAG}/{NAME}")
    else:
        print(f"wrote {args.out} (not published)")


if __name__ == "__main__":
    main()
