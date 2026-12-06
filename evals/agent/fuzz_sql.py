"""fuzz_sql.py RUN_DIR... : random queries from the SPEC grammar, compared with sqlite3. Prints pass rate per dir."""
import importlib.util, multiprocessing as mp, random, sqlite3, sys, json
sys.path.insert(0, 'hidden')
import types; sys.modules.setdefault('minisql', types.ModuleType('minisql'))
from test_t6_hidden import T, norm, key
COLS = {'emp': ['id', 'name', 'dept', 'salary', 'mgr', 'bonus'], 'dept': ['code', 'title', 'floor']}
NUM = {'id', 'salary', 'mgr', 'bonus', 'floor'}

def gen(rng):
    join = rng.random() < 0.35
    al = {'emp': 'e', 'dept': 'd'}
    tabs = ['emp', 'dept'] if join else [rng.choice(['emp', 'emp', 'dept'])]
    def col(num=None):
        t = rng.choice(tabs); cs = [c for c in COLS[t] if num is None or (c in NUM) == num]
        if not cs: t = 'emp'; cs = [c for c in COLS['emp'] if (c in NUM) == num]; 
        return f'{al[t]}.{rng.choice(cs)}' if join else rng.choice(cs) if t == tabs[0] else rng.choice(COLS[tabs[0]])
    def lit(num):
        return str(rng.choice([0, 1, 3, 80, 95, 100, 120, -5])) if num else "'" + rng.choice(['eng', 'ops', 'Ann', 'a', 'Z', "O''Neil", '']) + "'"
    def nexpr(d=0):
        r = rng.random()
        if d > 1 or r < 0.4: return col(True)
        if r < 0.55: return lit(True)
        if r < 0.8: return f'({nexpr(d+1)} {rng.choice("+-*")} {nexpr(d+1)})'
        if r < 0.9: return f'ABS({nexpr(d+1)})'
        return f'COALESCE({col(True)}, {nexpr(d+1)})'
    def sexpr():
        r = rng.random()
        if r < 0.6: return col(False)
        if r < 0.8: return f'{rng.choice(["LOWER","UPPER"])}({col(False)})'
        return lit(False)
    def cond(d=0):
        r = rng.random()
        if d < 2 and r < 0.25: return f'({cond(d+1)} {rng.choice(["AND","OR"])} {cond(d+1)})'
        if d < 2 and r < 0.32: return f'NOT {cond(d+1)}'
        if r < 0.55: return f'{nexpr()} {rng.choice(["=","!=","<>","<","<=",">",">="])} {nexpr()}'
        if r < 0.65: return f'{sexpr()} {rng.choice(["=","<",">="])} {sexpr()}'
        if r < 0.72: return f'{rng.choice([col(True), col(False)])} IS {rng.choice(["","NOT "])}NULL'
        if r < 0.8: return f'{nexpr()} BETWEEN {lit(True)} AND {lit(True)}'
        if r < 0.88: return f'{col(True)} IN ({", ".join(lit(True) for _ in range(rng.randint(1,3)))}{", NULL" if rng.random()<0.2 else ""})'
        return f"{col(False)} LIKE '{rng.choice(['%e%','a%','_o%','%','%n','E__'])}'"
    frm = 'emp e' if join else tabs[0]
    if join:
        frm = f'emp e {rng.choice(["JOIN","LEFT JOIN","INNER JOIN"])} dept d ON e.dept = d.code' + (f' AND {cond(2)}' if rng.random() < 0.2 else '')
    where = f' WHERE {cond()}' if rng.random() < 0.7 else ''
    if rng.random() < 0.35:
        g = col(False) if rng.random() < 0.7 else col(True)
        aggs = [f'{rng.choice(["SUM","AVG","MIN","MAX","COUNT"])}({nexpr(1)})' for _ in range(rng.randint(1, 2))]
        if rng.random() < 0.4: aggs.append('COUNT(*)')
        if rng.random() < 0.2: aggs.append(f'COUNT(DISTINCT {col()})')
        having = f' HAVING COUNT(*) {rng.choice([">=", ">", "="])} {rng.choice([1, 2])}' if rng.random() < 0.3 else ''
        sel = [g] + aggs
        return f'SELECT {", ".join(sel)} FROM {frm}{where} GROUP BY {g}{having}', False
    if rng.random() < 0.15:
        aggs = [f'{rng.choice(["SUM","AVG","MIN","MAX","COUNT"])}({nexpr(1)})' for _ in range(rng.randint(1, 3))]
        return f'SELECT {", ".join(aggs)} FROM {frm}{where}', False
    sel = [rng.choice([nexpr(), sexpr(), col()]) for _ in range(rng.randint(1, 3))]
    distinct = 'DISTINCT ' if rng.random() < 0.15 else ''
    sql = f'SELECT {distinct}{", ".join(sel)} FROM {frm}{where}'
    if rng.random() < 0.6 and not distinct:
        idc = 'e.id' if join else ('id' if tabs[0] == 'emp' else 'code')
        sql += f' ORDER BY {rng.choice([nexpr(), sexpr(), col()])} {rng.choice(["","ASC","DESC"])}, {idc}'
        if rng.random() < 0.3: sql += f' LIMIT {rng.randint(0,4)}' + (f' OFFSET {rng.randint(0,3)}' if rng.random() < 0.5 else '')
        return sql, True
    return sql, False

DB = None
def sq(sql):
    global DB
    if DB is None:
        DB = sqlite3.connect(':memory:')
        for t, rows in T.items():
            cs = list(rows[0]); DB.execute(f'CREATE TABLE {t} ({", ".join(cs)})')
            DB.executemany(f'INSERT INTO {t} VALUES ({", ".join("?"*len(cs))})', [tuple(r[c] for c in cs) for r in rows])
    return DB.execute(sql).fetchall()

def check(args):
    d, cases = args
    spec = importlib.util.spec_from_file_location('m', d + '/minisql.py'); m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, d); spec.loader.exec_module(m)
    ok, fails = 0, []
    for sql, ordered in cases:
        want = [tuple(norm(v) for v in r) for r in sq(sql)]
        try:
            got = [tuple(norm(v) for v in r) for r in m.query(sql, T)]
            if not ordered: want, got = sorted(want, key=key), sorted(got, key=key)
            good = got == want and all(type(a) is type(b) or (a is None and b is None) for g, w in zip(got, want) for a, b in zip(g, w))
        except Exception as e:
            good, got = False, repr(e)[:120]
        if good: ok += 1
        elif len(fails) < 4: fails.append((sql, str(want)[:120], str(got)[:120]))
    return d, ok, len(cases), fails

if __name__ == '__main__':
    rng = random.Random(7); cases = []
    while len(cases) < 600:
        sql, o = gen(rng)
        try: sq(sql)
        except Exception: continue
        cases.append((sql, o))
    with mp.Pool(4) as p:
        for d, ok, n, fails in p.imap(check, [(d, cases) for d in sys.argv[1:]]):
            print(json.dumps({'dir': d.split('/')[-1], 'ok': ok, 'n': n, 'fails': fails}))
