#!/usr/bin/env python3
"""Engine-neutral speed bench over an OpenAI-compatible /v1/chat/completions (llama.cpp, Strata, ours).
Measures everything on the client from the stream: time to first token, decode tok/s, prompt tok/s.

usage: bench_api.py PORT LABEL [--reps N] [--effort off|low|high] [--long FILE] [--out results.jsonl]
"""
import argparse, json, time, urllib.request, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('port'); ap.add_argument('label')
ap.add_argument('--reps', type=int, default=2)
ap.add_argument('--effort', default='off')
ap.add_argument('--max-tokens', type=int, default=1024)
ap.add_argument('--long', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'needle', 'n30000.txt'))
ap.add_argument('--out', default='bench_results.jsonl')
ap.add_argument('--skip-long', action='store_true')
ap.add_argument('--greedy', action='store_true', help='temperature 0 (default: Qwen thinking defaults 1.0/0.95/20)')
a = ap.parse_args()
URL = f'http://127.0.0.1:{a.port}/v1/chat/completions'

PROMPTS = {
    'code': 'Write a complete, well-commented C++17 program that implements an LRU cache template class with '
            'get/put, a thread-safe wrapper using std::shared_mutex, and a main() with tests. Code only.',
    'prose': 'Write a long, vivid short story (about 900 words) about a lighthouse keeper on a remote island who '
             'discovers that the light is being used to send messages to someone across the sea.',
    'json': 'Produce a JSON array of 40 fictional employees, each with id, name, email, department, salary, '
            'start_date and a list of 3 skills. Output only the JSON.',
}


def run(messages, max_tokens):
    body = {'messages': messages, 'max_tokens': max_tokens, 'stream': True,
            'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'reasoning_effort': a.effort, 'enable_thinking': a.effort != 'off'},
            'reasoning_effort': a.effort}
    if a.greedy:
        body.update(temperature=0)
    else:
        body.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); t_first = t_last = None; n_chunks = 0; usage = None; timings = None; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode('utf-8', 'replace').strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            j = json.loads(line[6:])
            if j.get('usage'):
                usage = j['usage']
            if j.get('timings'):
                timings = j['timings']
            for c in j.get('choices') or []:
                d = c.get('delta') or {}
                piece = (d.get('content') or '') + (d.get('reasoning_content') or '') + (d.get('reasoning') or '')
                if piece:
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now; n_chunks += 1; text.append(piece)
    ct = (usage or {}).get('completion_tokens') or n_chunks
    pt = (usage or {}).get('prompt_tokens')
    ttft = (t_first or time.time()) - t0
    dec = (ct - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first else 0
    return dict(prompt_tokens=pt, completion_tokens=ct, ttft=round(ttft, 3), decode_tps=round(dec, 1),
                prompt_tps=round(pt / ttft, 1) if pt and ttft else None, server_timings=timings, text=''.join(text))


res = []
def rec(kind, r):
    r = dict(label=a.label, kind=kind, effort=a.effort, greedy=a.greedy, **r)
    print(f"{a.label:28s} {kind:8s} prompt {r['prompt_tokens']} tok ttft {r['ttft']:7.2f}s "
          f"(~{r['prompt_tps']} tok/s) | gen {r['completion_tokens']} tok @ {r['decode_tps']} tok/s"
          + (f" | server {r['server_timings'].get('predicted_per_second', 0):.1f} tok/s"
             if r['server_timings'] else ''), flush=True)
    t = r.pop('text'); r['text_head'] = t[:200]
    res.append(r)

run([{'role': 'user', 'content': 'Say hi.'}], 8)  # warm-up
for rep in range(a.reps):
    for k, p in PROMPTS.items():
        rec(k, run([{'role': 'user', 'content': p}], a.max_tokens))
if not a.skip_long and os.path.exists(a.long):
    doc = open(a.long).read()
    rec('long', run([{'role': 'user', 'content': doc}], 256))
with open(a.out, 'a') as f:
    for r in res:
        f.write(json.dumps(r) + '\n')
by = {}
for r in res:
    by.setdefault(r['kind'], []).append(r['decode_tps'])
print('SUMMARY', a.label, {k: round(sum(v) / len(v), 1) for k, v in by.items()})
