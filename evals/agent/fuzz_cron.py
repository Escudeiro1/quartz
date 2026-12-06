import importlib.util, json, random, sys, signal
from datetime import datetime, timedelta
def load(d):
    s = importlib.util.spec_from_file_location('c' + str(abs(hash(d))), d + '/cron.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ref = load('ref_t2')
MON = 'JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split(); DOW = 'SUN MON TUE WED THU FRI SAT'.split()
def item(rng, lo, hi, names):
    r = rng.random()
    v = lambda: (rng.choice(names) if names and rng.random() < 0.3 else str(rng.randint(lo, hi)))
    if r < 0.25: return '*'
    if r < 0.4: return f'*/{rng.randint(1, max(1,(hi-lo)//2))}'
    if r < 0.65: return v()
    a, b = sorted(rng.sample(range(lo, hi + 1), 2))
    s = f'{a}-{b}' if not names or rng.random() < 0.5 else f'{names[a - lo] if lo + len(names) > a else a}-{names[b - lo] if lo + len(names) > b else b}'
    return s + (f'/{rng.randint(1, 4)}' if rng.random() < 0.4 else '')
def field(rng, lo, hi, names=None):
    return ','.join(item(rng, lo, hi, names) for _ in range(1 if rng.random() < 0.7 else rng.randint(2, 3)))
def gen(rng):
    if rng.random() < 0.05: return rng.choice(['@yearly', '@monthly', '@weekly', '@daily', '@hourly', '@midnight', '@annually'])
    if rng.random() < 0.08:  # invalid
        return rng.choice(['* * * *', '61 * * * *', '* * * * 9', '5-1 * * * *', '*/0 * * * *', '* * 0 * *', '3/2 * * * *', '* * * XYZ *', '1,,2 * * * *'])
    return ' '.join([field(rng, 0, 59), field(rng, 0, 23), field(rng, 1, 31) if rng.random() < 0.6 else '*', field(rng, 1, 12, MON) if rng.random() < 0.5 else '*',
                     field(rng, 0, 7, DOW + ['SUN']) if rng.random() < 0.5 else '*'])
def res(m, e, t):
    try: return ('ok', m.next_fire(e, t).isoformat(), m.matches(e, t))
    except ValueError: return ('ValueError',)
    except Exception as x: return ('crash', type(x).__name__)
class TO(Exception): pass
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
rng = random.Random(11)
cases = []
for _ in range(1500):
    e = gen(rng); t = datetime(2024, 1, 1) + timedelta(minutes=rng.randint(0, 3 * 525600))
    cases.append((e, t, res(ref, e, t)))
for d in sys.argv[1:]:
    m = load(d); ok = 0; fails = []
    for e, t, want in cases:
        signal.alarm(3)
        try: got = res(m, e, t)
        except TO: got = ('timeout',)
        signal.alarm(0)
        if got == want: ok += 1
        elif len(fails) < 3: fails.append((e, t.isoformat(), want, got))
    print(json.dumps({'dir': d.split('/')[-1], 'ok': ok, 'n': len(cases), 'fails': fails}))
