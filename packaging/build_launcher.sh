#!/bin/sh
# Build the launcher for both platforms. Needs Go 1.24 or newer.
# sh packaging/build_launcher.sh <output dir>
#
# AUTOAMV_RELEASE=v4.0.0 builds the launcher published with that GitHub release: downloads come
# from the release, updates from its siblings, public keys from release-keys.txt, and
# development options are left out. The signed update list (update_feed.py) supplies the
# error report address; without one, reports are off unless AUTOAMV_REPORT_URL is set.
# It also builds the signrelease tool.
#
# Development builds: AUTOAMV_SOURCE (download URL) and AUTOAMV_PUBLIC_KEYS (comma-separated
# base64 Ed25519 keys). AUTOAMV_REPORT_URL receives error reports. Defaults to
# $AUTOAMV_SOURCE/errors; "off" disables it. AUTOAMV_LAUNCHER_VERSION pretends to be another
# launcher version, to test launcher self-updates.
set -e
out="${1:?usage: build_launcher.sh <output dir>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/launcher"
export CGO_ENABLED=0 GOARCH=amd64 GOTOOLCHAIN=local GOFLAGS=-mod=readonly

fail() { echo "$1" >&2; exit 1; }
source="${AUTOAMV_SOURCE:-}"
keys="${AUTOAMV_PUBLIC_KEYS:-}"
report="${AUTOAMV_REPORT_URL:-}"
tags=""
if [ -n "${AUTOAMV_RELEASE:-}" ]; then
  echo "$AUTOAMV_RELEASE" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z]+(\.[0-9A-Za-z]+)*)?$' \
    || fail "AUTOAMV_RELEASE must look like v4.0.0 or v4.0.0-alpha.2"
  repo="${AUTOAMV_REPO:-hesnon1220/video_analyze}"
  [ -n "$source" ] || source="https://github.com/$repo/releases/download/$AUTOAMV_RELEASE"
  [ -n "$keys" ] || keys="$(tr -d '\r' < "$here/release-keys.txt" | grep -Ev '^(#|$)' | paste -sd, -)"
  [ -n "$keys" ] || fail "no public keys in release-keys.txt"
  case "$source" in https://*) ;; *) fail "release source must use HTTPS" ;; esac
  report="${report:-off}"
  tags="-tags release"
fi
flags="-s -w -X main.defaultSource=$source -X main.publicKeys=$keys -X main.reportURL=$report"
if [ -n "${AUTOAMV_LAUNCHER_VERSION:-}" ]; then
  [ -z "$tags" ] || fail "AUTOAMV_LAUNCHER_VERSION is only for development builds"
  flags="$flags -X main.version=$AUTOAMV_LAUNCHER_VERSION"
fi
go vet ./...
GOOS=windows go vet ./...
go test ./...
go vet -tags release .
GOOS=windows go vet -tags release .
go test -tags release .
GOOS=linux go build $tags -trimpath -ldflags "$flags" -o "$out/autoamv" .
GOOS=windows go build $tags -trimpath -ldflags "$flags -H=windowsgui" -o "$out/AutoAMV.exe" .
GOOS=linux go build -trimpath -o "$out/signrelease" ./cmd/signrelease
GOOS=windows go build -trimpath -o "$out/signrelease.exe" ./cmd/signrelease
echo "built $out"
