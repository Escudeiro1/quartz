#!/bin/bash
# Long-context speed: read one prompt once, then 4 decodes of 400 tokens (seeds 1234..1237) from that same prompt
# (QREPKEEP=1 restores the state after the prompt, the way the server reuses it). Also logs the lowest MemAvailable.
#   bench/longctx.sh LABEL PROMPT_FILE CTX [engine args, e.g. --kv-ram --kv8]
# Prompts: python3 bench/make_needle.py 225000 0.5 7 /tmp/n225k.txt  (prints the hidden number)
L=$1; F=$2; C=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
Q=${QBIN:-$HERE/../build/quartz}
OUT=${OUT:-.}
: > "$OUT/ram_$L.txt"; (while true; do awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo >> "$OUT/ram_$L.txt"; sleep 1; done) & MON=$!
QREPKEEP=1 timeout 5000 "$Q" --mtp 3 --chat --ctx "$C" "$@" -f "$F" --reps 4 -n 400 --temp 1 --top-p 0.95 --top-k 20 --show 0 > "$OUT/out_$L.txt" 2>&1
kill $MON
python3 - "$L" "$OUT" <<'PY'
import re,sys
L,O=sys.argv[1],sys.argv[2]; t=open(f'{O}/out_{L}.txt').read()
pre=re.search(r'\[0\] prefill (\d+) tokens in [\d.]+s \(([\d.]+) tok/s\)',t)
d=re.findall(r'decode (\d+) tokens in ([\d.]+)s = ([\d.]+) tok/s, ([\d.]+) tokens/step \((\d+) steps\)',t)
miss=re.search(r'block cache: \d+ of \d+ block reads missed \(([\d.]+)%\)',t)
err=[l for l in t.splitlines() if 'error' in l.lower() or 'not enough' in l]
if not pre or not d: print(f'[{L}] FAILED', err[:3]); sys.exit()
tok=sum(int(x[0]) for x in d); sec=sum(float(x[1]) for x in d); steps=sum(int(x[4]) for x in d)
ram=min(int(x) for x in open(f'{O}/ram_{L}.txt').read().split())
print(f'[{L}] prompt {pre[1]} prefill {pre[2]} | decode mean {tok/sec:.1f} tok/s ({", ".join(x[2] for x in d)}) | {1000*sec/steps:.2f} ms/step, {tok/steps:.2f} tok/step | miss {miss[1] if miss else "-"}% | min avail {ram} MB')
PY
