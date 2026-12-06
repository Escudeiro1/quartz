import math, sqlite3
import pytest
import minisql

T = {
    'emp': [
        {'id': 1, 'name': 'Ann', 'dept': 'eng', 'salary': 120, 'mgr': None, 'bonus': 10.5},
        {'id': 2, 'name': 'bob', 'dept': 'eng', 'salary': 100, 'mgr': 1, 'bonus': None},
        {'id': 3, 'name': 'Cid', 'dept': 'ops', 'salary': 80, 'mgr': 1, 'bonus': 3.0},
        {'id': 4, 'name': 'dee', 'dept': 'ops', 'salary': None, 'mgr': 3, 'bonus': None},
        {'id': 5, 'name': "O'Neil", 'dept': None, 'salary': 95, 'mgr': 2, 'bonus': 7.25},
        {'id': 6, 'name': 'Eve', 'dept': 'sales', 'salary': 100, 'mgr': 1, 'bonus': 0.0},
        {'id': 7, 'name': 'al_x', 'dept': 'eng', 'salary': 130, 'mgr': 2, 'bonus': 12.0},
    ],
    'dept': [
        {'code': 'eng', 'title': 'Engineering', 'floor': 3},
        {'code': 'ops', 'title': 'Operations', 'floor': 1},
        {'code': 'hr', 'title': 'People', 'floor': None},
    ],
}

Q = [
    ("SELECT name FROM emp WHERE salary > 99 ORDER BY id", True),
    ("SELECT id, salary * 2 + 1 AS s FROM emp ORDER BY s DESC, id", True),
    ("SELECT name FROM emp WHERE salary IS NULL OR dept IS NULL ORDER BY id", True),
    ("SELECT name FROM emp WHERE NOT (dept = 'eng') ORDER BY id", True),
    ("SELECT name FROM emp WHERE dept != 'eng' ORDER BY id", True),
    ("SELECT name FROM emp WHERE salary BETWEEN 95 AND 120 ORDER BY name", True),
    ("SELECT name FROM emp WHERE id IN (1, 3, 99) ORDER BY id DESC", True),
    ("SELECT name FROM emp WHERE name LIKE 'a%' ORDER BY id", True),
    ("SELECT name FROM emp WHERE name LIKE '%e_' ORDER BY id", True),
    ("SELECT name FROM emp WHERE name LIKE 'O''%'", False),
    ("SELECT DISTINCT dept FROM emp ORDER BY dept", True),
    ("SELECT COUNT(*), COUNT(salary), COUNT(DISTINCT dept), SUM(salary), MIN(name), MAX(bonus) FROM emp", True),
    ("SELECT AVG(salary) FROM emp", True),
    ("SELECT SUM(salary), AVG(bonus), COUNT(*) FROM emp WHERE id > 100", True),
    ("SELECT dept, COUNT(*) AS n, SUM(salary) FROM emp GROUP BY dept ORDER BY n DESC, dept", True),
    ("SELECT dept, AVG(salary) FROM emp GROUP BY dept HAVING COUNT(*) > 1 ORDER BY dept", True),
    ("SELECT dept, MAX(salary) - MIN(salary) AS spread FROM emp WHERE dept IS NOT NULL GROUP BY dept ORDER BY spread DESC, dept", True),
    ("SELECT e.name, d.title FROM emp e JOIN dept d ON e.dept = d.code ORDER BY e.id", True),
    ("SELECT e.name, d.title FROM emp AS e LEFT JOIN dept AS d ON e.dept = d.code ORDER BY e.id", True),
    ("SELECT d.title, COUNT(e.id) FROM dept d LEFT OUTER JOIN emp e ON e.dept = d.code GROUP BY d.title ORDER BY d.title", True),
    ("SELECT e.name, m.name AS boss FROM emp e JOIN emp m ON e.mgr = m.id WHERE m.salary >= 100 ORDER BY e.id", True),
    ("SELECT e.name, m.name FROM emp e LEFT JOIN emp m ON e.mgr = m.id ORDER BY m.name, e.name", True),
    ("SELECT * FROM dept ORDER BY floor", True),
    ("SELECT * FROM dept d JOIN emp e ON e.dept = d.code AND e.salary > 100 ORDER BY e.id", True),
    ("SELECT name, COALESCE(bonus, salary, -1) FROM emp ORDER BY id", True),
    ("SELECT UPPER(name), LOWER(name), LENGTH(name) FROM emp ORDER BY LENGTH(name) DESC, id", True),
    ("SELECT ABS(salary - 110) AS d, name FROM emp ORDER BY d, id LIMIT 3", True),
    ("SELECT name FROM emp ORDER BY salary DESC, id LIMIT 2 OFFSET 1", True),
    ("SELECT name FROM emp ORDER BY salary, id", True),
    ("SELECT name, bonus FROM emp ORDER BY bonus DESC, id", True),
    ("SELECT name FROM emp WHERE salary = NULL", False),
    ("SELECT name FROM emp WHERE NOT salary > 100 ORDER BY id", True),
    ("SELECT name FROM emp WHERE salary > 90 AND (dept = 'eng' OR bonus > 5) ORDER BY id", True),
    ("select Name from emp", None),
    ("SELECT id FROM emp WHERE name < 'a' ORDER BY id", True),
    ("SELECT id FROM emp WHERE salary < 'a' ORDER BY id", True),
    ("SELECT -salary FROM emp WHERE id <= 3 ORDER BY 1", None),
    ("SELECT dept, COUNT(*) FROM emp GROUP BY dept HAVING SUM(salary) > 150 ORDER BY COUNT(*) DESC, dept", True),
    ("SELECT dept, SUM(bonus) FROM emp GROUP BY dept ORDER BY dept", True),
    ("SELECT COUNT(*) FROM emp e JOIN dept d ON e.dept = d.code WHERE d.floor > 1", True),
    ("SELECT id FROM emp WHERE id IN (1, NULL) ORDER BY id", True),
    ("SELECT id FROM emp WHERE id NOT IN (1, 2) ORDER BY id", None),
    ("SELECT salary FROM emp", False),
    ("SELECT DISTINCT salary FROM emp ORDER BY salary DESC", True),
    ("SELECT 1 + 2 * 3, 'it''s', NULL FROM dept LIMIT 1", True),
]
ERR = ["SELEC name FROM emp", "SELECT nope FROM emp", "SELECT name FROM nope", "SELECT name FROM emp WHERE",
       "SELECT code FROM dept d JOIN dept e ON d.code = e.code", "SELECT name FROM emp ORDER"]


def sqlite_rows(sql):
    db = sqlite3.connect(':memory:')
    for t, rows in T.items():
        cols = list(rows[0])
        db.execute(f'CREATE TABLE {t} ({", ".join(cols)})')
        db.executemany(f'INSERT INTO {t} VALUES ({", ".join("?" * len(cols))})', [tuple(r[c] for c in cols) for r in rows])
    return db.execute(sql).fetchall()


def norm(v):
    return round(v, 9) if isinstance(v, float) else v


def key(row):
    return tuple((0, '') if v is None else (1, v) if isinstance(v, (int, float)) else (2, v) for v in row)


@pytest.mark.parametrize('sql,ordered', [q for q in Q if q[1] is not None])
def test_query(sql, ordered):
    want = [tuple(norm(v) for v in r) for r in sqlite_rows(sql)]
    got = [tuple(norm(v) for v in r) for r in minisql.query(sql, T)]
    if not ordered:
        want, got = sorted(want, key=key), sorted(got, key=key)
    assert got == want
    for g, w in zip(got, want):
        for a, b in zip(g, w):
            assert type(a) is type(b) or (a is None and b is None), (g, w)


@pytest.mark.parametrize('sql', ERR)
def test_errors(sql):
    with pytest.raises(ValueError):
        minisql.query(sql, T)
