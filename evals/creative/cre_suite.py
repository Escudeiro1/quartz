#!/usr/bin/env python3
"""cre_suite.py CONFIG REP TASK... -> runs opencode on open-ended tasks, records stats in results.jsonl (judged separately)
CONFIG: low | high | xhigh. TASKS: c1_game c2_art c3_adventure c4_notes. Runs land in evals/creative/runs/."""
import json, os, re, shutil, subprocess, sys, time
S = os.path.dirname(os.path.abspath(__file__))
OC = os.path.join(os.path.dirname(S), 'opencode.sh')
LOG = os.environ.get('QUARTZ_LOG', os.path.join(os.path.dirname(os.path.dirname(S)), 'server', 'engine.log'))
M = ['-m', 'quartz/Qwen4-35B-A3B-UD-IQ4_XS']
CFG = {'low': M + ['--variant', 'low'], 'high': M + ['--variant', 'high'], 'xhigh': M + ['--variant', 'xhigh']}
PROMPTS = {
 'c1_game': "Design and build an original little browser game in a single file, index.html (no external files, libraries or network). Theme: a lighthouse keeper during a storm. Be inventive: I want mechanics that fit the theme, not a reskin of a classic game. It must be playable with keyboard and/or mouse and have a start screen. Also write README.md explaining how to play and your design choices.",
 'c2_art': "Write art.py (Python standard library only) that generates an original generative-art poster as poster.svg (portrait, about 800x1100), on the theme 'memory of a city'. Every seed (python3 art.py --seed N) should give a different piece that still clearly belongs to the same series. Run it for seeds 1, 2 and 3 (poster_1.svg, poster_2.svg, poster_3.svg) and check the files are valid SVG. Briefly describe your artistic idea in IDEA.md.",
 'c3_adventure': "Write a small text adventure in Python (adventure.py, standard library only, reads commands from stdin) set in an abandoned mountain observatory. It needs atmosphere, a few rooms, and at least one puzzle that is not just finding a key for a door. Put the full solution in WALKTHROUGH.txt as one command per line, and write test_adventure.py that pipes the walkthrough into the game and checks that it reaches the ending. Run the test.",
 'c4_notes': "notes/ holds a sample of my plain-text notes. Build a command-line tool (Python, standard library only, notes.py) that helps me get more out of notes like these. Decide yourself what would be most useful; be inventive, but it must actually work on this sample. Explain what you built and why in DESIGN.md, and add tests.",
}
RX = re.compile(r'prompt (\d+) tok, reused (\d+).*?read (\d+) in ([\d.]+) s.*?\| reply (\d+) tok in ([\d.]+) s')

def main():
    cfg, rep, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
    for task in tasks:
        d = os.path.join(S, 'runs', f'{cfg}_{task}_r{rep}')
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(os.path.join(S, 'fix', task), d)
        off = os.path.getsize(LOG); t0 = time.time()
        with open(d + '.out', 'w') as out:
            try:
                rc = subprocess.run([OC, 'run', '--dir', d, *CFG[cfg], PROMPTS[task]], stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT, timeout=3600).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        wall = time.time() - t0
        with open(LOG, errors='replace') as f:
            f.seek(off); lines = f.read()
        reqs = [tuple(map(float, m.groups())) for m in RX.finditer(lines)]
        res = {'cfg': cfg, 'task': task, 'rep': rep, 'rc': rc, 'wall_s': round(wall, 1), 'requests': len(reqs),
               'gen_tokens': int(sum(r[4] for r in reqs)), 'gen_s': round(sum(r[5] for r in reqs), 1),
               'max_prompt': int(max([r[0] for r in reqs] or [0])),
               'tps': round(sum(r[4] for r in reqs) / max(1e-9, sum(r[5] for r in reqs)), 1)}
        with open(os.path.join(S, 'results.jsonl'), 'a') as f:
            f.write(json.dumps(res) + '\n')
        print(json.dumps(res), flush=True)

if __name__ == '__main__':
    main()
