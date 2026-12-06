#!/bin/bash
# opencode with its own config/state dirs (evals/opencode.json: the Quartz provider on 127.0.0.1:8090),
# so test runs do not touch your normal sessions. OPENCODE = path of the opencode binary.
HERE=$(cd "$(dirname "$0")" && pwd)
B=${OC_HOME:-$HERE/.ochome}
export XDG_CONFIG_HOME=$B/config XDG_DATA_HOME=$B/data XDG_CACHE_HOME=$B/cache XDG_STATE_HOME=$B/state
# opencode caps a reply at 32000 tokens otherwise, and Qwen4 can think for longer than that
export OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=131072
mkdir -p "$XDG_CONFIG_HOME/opencode" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
cp "$HERE/opencode.json" "$XDG_CONFIG_HOME/opencode/opencode.json"
exec "${OPENCODE:-opencode}" "$@"
