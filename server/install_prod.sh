#!/usr/bin/env bash
# Install the current build + server into prod/ (what quartz.service runs), so rebuilding or editing
# the dev tree never touches production. Restart afterwards: systemctl --user restart quartz.service
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
P=$ROOT/prod
mkdir -p "$P/build" "$P/server/webui"
cp "$ROOT/build/quartz" "$P/build/quartz.new" && mv "$P/build/quartz.new" "$P/build/quartz"
cp "$ROOT/server/quartz_server.py" "$P/server/"
cp -r "$ROOT/server/webui/." "$P/server/webui/"
echo "installed into $P (engine $(md5sum < "$P/build/quartz" | cut -c1-8))"
