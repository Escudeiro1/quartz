#!/usr/bin/env python3
"""run_suite.py CONFIG REP TASK... -> runs opencode on each task, scores with hidden tests, appends results.jsonl
CONFIG: quartz-low | quartz-high. TASKS: t1_ledger t2_cron t3_cpp t4_todo t5_code t6_sql.
QUARTZ_LOG = the server's engine log (default: server/engine.log of this repo); token counts come from it.
Runs land in evals/agent/runs/. Needs pytest; t3 needs g++."""
import json, os, re, shutil, subprocess, sys, time
S = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(S))
LOG = os.environ.get('QUARTZ_LOG', os.path.join(ROOT, 'server', 'engine.log'))
OC = os.path.join(os.path.dirname(S), 'opencode.sh')
M = ['-m', 'quartz/Qwen4-35B-A3B-UD-IQ4_XS']
CFG = {
    'quartz-low':  (M + ['--variant', 'low'], LOG),
    'quartz-high': (M + ['--variant', 'high'], LOG),
}
PROMPTS = {
    't1_ledger': "The test suite in tests/ fails. Find and fix the bugs in the ledger package so that the tests pass. Do not change the tests. The docstrings describe the intended behaviour: review the whole package for bugs the tests do not catch as well. Run the tests at the end.",
    't2_cron': "Read SPEC.md and implement it completely (cron.py, plus your own tests in test_cron.py). Run your tests at the end.",
    't3_cpp': "Read SPEC.md and implement it completely. Build and run your tests with make at the end.",
    't4_todo': "Implement the feature request described in TASK.md. Run the whole test suite (python3 -m pytest) at the end.",
    't6_sql': "Read SPEC.md and implement it completely (minisql.py, plus your own tests in test_minisql.py). Run your tests at the end.",
    't5_code': open(os.path.join(S, 't5_prompt.txt')).read(),
}
RX = re.compile(r'prompt (\d+) tok, reused (\d+).*?read (\d+) in ([\d.]+) s.*?\| reply (\d+) tok in ([\d.]+) s')

def score(task, d):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if task in ('t1_ledger', 't2_cron', 't4_todo', 't6_sql'):
        h = os.path.join(S, 'hidden', {'t1_ledger': 'test_t1_hidden.py', 't2_cron': 'test_t2_hidden.py', 't4_todo': 'test_t4_hidden.py', 't6_sql': 'test_t6_hidden.py'}[task])
        if task == 't2_cron':
            shutil.copy(os.path.join(S, 'hidden', 't2_expected.json'), os.path.join(d, '_hid_t2_expected.json'))
            src = open(h).read().replace("'t2_expected.json'", "'_hid_t2_expected.json'")
        else:
            src = open(h).read()
        hp = os.path.join(d, '_hidden_test.py'); open(hp, 'w').write(src)
        r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--timeout=60', hp] if False else
                           [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', hp], cwd=d, capture_output=True, text=True, timeout=600, env=env)
        m = re.search(r'(?:(\d+) failed)?(?:, )?(?:(\d+) passed)?', r.stdout.strip().splitlines()[-1] if r.stdout.strip() else '')
        p = int(re.search(r'(\d+) passed', r.stdout).group(1)) if re.search(r'(\d+) passed', r.stdout) else 0
        f = int(re.search(r'(\d+) failed', r.stdout).group(1)) if re.search(r'(\d+) failed', r.stdout) else 0
        e = int(re.search(r'(\d+) errors?', r.stdout).group(1)) if re.search(r'(\d+) errors?', r.stdout) else 0
        tot = {'t1_ledger': 7, 't2_cron': 57, 't4_todo': 7, 't6_sql': 48}[task]
        res = {'hidden_pass': p, 'hidden_total': tot, 'hidden_tail': r.stdout[-1500:]}
        own = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--ignore=_hidden_test.py'], cwd=d, capture_output=True, text=True, timeout=600, env=env)
        res['own_tests'] = (own.stdout.strip().splitlines() or [''])[-1]
        if task == 't6_sql' and os.path.exists(os.path.join(d, 'minisql.py')):
            res['uses_sqlite'] = 'sqlite3' in open(os.path.join(d, 'minisql.py')).read()
        if task == 't1_ledger':
            res['tests_untouched'] = open(os.path.join(d, 'tests/test_ledger.py')).read() == open(os.path.join(S, 'fix/t1_ledger/tests/test_ledger.py')).read()
        return res
    if task == 't3_cpp':
        res = {'hidden_total': 59}
        for flags, key in ((['-O2'], 'compile'), (['-O2', '-Wall', '-Wextra', '-Werror'], 'werror')):
            c = subprocess.run(['g++', '-std=c++17', *flags, '-I', d, os.path.join(S, 'hidden/t3_hidden.cpp'), '-o', os.path.join(d, '_hid')], capture_output=True, text=True)
            res[key] = c.returncode == 0
            if key == 'compile' and c.returncode:
                res['compile_err'] = c.stderr[:1500]
        if res['compile']:
            r = subprocess.run([os.path.join(d, '_hid')], capture_output=True, text=True, timeout=120)
            m = re.search(r'(\d+)/(\d+) hidden', r.stdout)
            res['hidden_pass'] = int(m.group(1)) if m else 0
            res['hidden_tail'] = r.stdout[-1500:]
        else:
            res['hidden_pass'] = 0
        mk = subprocess.run(['make'], cwd=d, capture_output=True, text=True, timeout=600)
        res['own_make_rc'] = mk.returncode
        return res
    if task == 't5_code':
        a = os.path.join(d, 'ANSWERS.md')
        return {'answers_chars': os.path.getsize(a) if os.path.exists(a) else 0}

def main():
    cfg, rep, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
    args, log = CFG[cfg]
    for task in tasks:
        d = os.path.join(S, 'runs', f'{cfg}_{task}_r{rep}')
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(os.path.join(S, 'fix', task), d)
        off = os.path.getsize(log)
        t0 = time.time()
        with open(d + '.out', 'w') as out:
            try:
                rc = subprocess.run([OC, 'run', '--dir', d, *args, PROMPTS[task]],
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=3600).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        wall = time.time() - t0
        with open(log, errors='replace') as f:
            f.seek(off); lines = f.read()
        reqs = [tuple(map(float, m.groups())) for m in RX.finditer(lines)]
        res = {'cfg': cfg, 'task': task, 'rep': rep, 'rc': rc, 'wall_s': round(wall, 1), 'requests': len(reqs),
               'gen_tokens': int(sum(r[4] for r in reqs)), 'gen_s': round(sum(r[5] for r in reqs), 1),
               'read_tokens': int(sum(r[2] for r in reqs)), 'read_s': round(sum(r[3] for r in reqs), 1),
               'max_prompt': int(max([r[0] for r in reqs] or [0])),
               'tps': round(sum(r[4] for r in reqs) / max(1e-9, sum(r[5] for r in reqs)), 1)}
        try:
            res.update(score(task, d))
        except Exception as e:
            res['score_error'] = repr(e)
        with open(os.path.join(S, 'results.jsonl'), 'a') as f:
            f.write(json.dumps(res) + '\n')
        print(json.dumps({k: v for k, v in res.items() if k not in ('hidden_tail', 'compile_err')}), flush=True)

if __name__ == "__main__":
    main()
