#!/bin/sh
# Build the launcher for both platforms. Needs Go 1.24 or newer.
# sh packaging/build_launcher.sh <output dir>
# Optional: AUTOAMV_SOURCE (download URL) and AUTOAMV_PUBLIC_KEYS (comma-separated base64 Ed25519 keys).
# AUTOAMV_REPORT_URL receives error reports. Defaults to $AUTOAMV_SOURCE/errors; "off" disables it.
set -e
out="${1:?usage: build_launcher.sh <output dir>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
cd "$(dirname "$0")/launcher"
export CGO_ENABLED=0 GOARCH=amd64 GOTOOLCHAIN=local GOFLAGS=-mod=readonly
flags="-s -w -X main.defaultSource=${AUTOAMV_SOURCE:-} -X main.publicKeys=${AUTOAMV_PUBLIC_KEYS:-} -X main.reportURL=${AUTOAMV_REPORT_URL:-}"
go vet ./...
GOOS=windows go vet ./...
go test ./...
GOOS=linux go build -trimpath -ldflags "$flags" -o "$out/autoamv" .
GOOS=windows go build -trimpath -ldflags "$flags -H=windowsgui" -o "$out/AutoAMV.exe" .
echo "built $out"
