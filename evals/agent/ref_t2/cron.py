from datetime import datetime, timedelta
MAC = {'@yearly': '0 0 1 1 *', '@annually': '0 0 1 1 *', '@monthly': '0 0 1 * *', '@weekly': '0 0 * * 0',
       '@daily': '0 0 * * *', '@midnight': '0 0 * * *', '@hourly': '0 * * * *'}
MON = {n: i + 1 for i, n in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}
DOW = {n: i for i, n in enumerate('SUN MON TUE WED THU FRI SAT'.split())}
RANGES = [(0, 59, {}), (0, 23, {}), (1, 31, {}), (1, 12, MON), (0, 7, DOW)]
def val(s, lo, hi, names):
    if s.upper() in names: return names[s.upper()]
    if not s.isdigit(): raise ValueError(s)
    v = int(s)
    if not lo <= v <= hi: raise ValueError(s)
    return v
def field(f, lo, hi, names):
    out = set()
    for it in f.split(','):
        if not it: raise ValueError('empty')
        step = 1
        if '/' in it:
            it, st = it.split('/', 1)
            if not st.isdigit() or int(st) < 1: raise ValueError('step')
            step = int(st)
            if it != '*' and '-' not in it: raise ValueError('step on number')
        if it == '*': a, b = lo, hi
        elif '-' in it:
            x, y = it.split('-', 1); a, b = val(x, lo, hi, names), val(y, lo, hi, names)
            if a > b: raise ValueError('rev')
        else: a = b = val(it, lo, hi, names)
        out.update(range(a, b + 1, step))
    return out
def parse(expr):
    expr = expr.strip()
    expr = MAC.get(expr.lower(), expr)
    fs = expr.split()
    if len(fs) != 5: raise ValueError('fields')
    sets = [field(f, *r) for f, r in zip(fs, RANGES)]
    if 7 in sets[4]: sets[4].add(0)
    return sets, fs[2] != '*', fs[4] != '*'
def daymatch(p, d):
    s, rdom, rdow = p
    dm = d.day in s[2]; ww = (d.weekday() + 1) % 7 in s[4]
    if rdom and rdow: return dm or ww
    return dm and ww
def matches(expr, dt):
    p = parse(expr); s = p[0]
    return dt.minute in s[0] and dt.hour in s[1] and dt.month in s[3] and daymatch(p, dt)
def next_fire(expr, after):
    p = parse(expr); s = p[0]
    t = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    day = t.replace(hour=0, minute=0)
    for _ in range(366 * 30):
        if day.month in s[3] and daymatch(p, day):
            for h in sorted(s[1]):
                for m in sorted(s[0]):
                    c = day.replace(hour=h, minute=m)
                    if c >= t: return c
        day = day + timedelta(days=1)
    raise ValueError('never fires')
