import csv, io, json, subprocess, sys
from datetime import date
import pytest
from todo.store import Store


def S(tmp_path):
    return Store(str(tmp_path / 'db.json'))


def test_defaults_and_validation(tmp_path):
    s = S(tmp_path)
    t = s.add('a')
    assert t.priority == 'med' and t.due is None
    with pytest.raises(ValueError):
        s.add('b', priority='urgent')
    assert len(s.list(include_done=True)) == 1


def test_due_roundtrip(tmp_path):
    s = S(tmp_path)
    s.add('a', priority='high', due=date(2025, 3, 9))
    raw = json.load(open(tmp_path / 'db.json'))
    assert raw['tasks'][0]['due'] == '2025-03-09'
    t = Store(str(tmp_path / 'db.json')).get(1)
    assert t.due == date(2025, 3, 9) and isinstance(t.due, date) and t.priority == 'high'


def test_old_db_loads(tmp_path):
    p = tmp_path / 'db.json'
    p.write_text(json.dumps({'next_id': 3, 'tasks': [
        {'id': 1, 'title': 'old', 'done': False, 'created': '2024-01-01T10:00:00'},
        {'id': 2, 'title': 'older', 'done': True, 'created': '2024-01-02T10:00:00'}]}))
    s = Store(str(p))
    assert [(t.priority, t.due) for t in s.list(include_done=True)] == [('med', None), ('med', None)]
    assert s.add('new').id == 3


def fill(s):
    s.add('c1', 'low', date(2025, 5, 1))
    s.add('c2', 'high', None)
    s.add('c3', 'med', date(2025, 4, 1))
    s.add('c4', 'high', date(2025, 4, 1))
    s.add('c5', 'low', None)
    s.done(4)


def test_sorts(tmp_path):
    s = S(tmp_path); fill(s)
    ids = lambda ts: [t.id for t in ts]
    assert ids(s.list()) == [1, 2, 3, 5]
    assert ids(s.list(include_done=True, sort='priority')) == [2, 4, 3, 1, 5]
    assert ids(s.list(include_done=True, sort='due')) == [3, 4, 1, 2, 5]
    assert ids(s.list(sort='due')) == [3, 1, 2, 5]
    with pytest.raises(ValueError):
        s.list(sort='title')


def test_overdue(tmp_path):
    s = S(tmp_path); fill(s)
    assert [t.id for t in s.list(overdue_on=date(2025, 4, 2))] == [3]
    assert [t.id for t in s.list(overdue_on=date(2025, 4, 1))] == []
    assert [t.id for t in s.list(include_done=True, overdue_on=date(2025, 6, 1))] == [1, 3]


def test_export(tmp_path):
    s = S(tmp_path); fill(s); s.add('say "hi", bob')
    j = json.loads(s.export('json'))
    assert len(j) == 6 and set(j[0]) == {'id', 'title', 'done', 'created', 'priority', 'due'}
    assert j[0]['due'] == '2025-05-01' and j[1]['due'] is None and j[3]['done'] is True
    rows = list(csv.reader(io.StringIO(s.export('csv'))))
    assert rows[0] == ['id', 'title', 'done', 'created', 'priority', 'due']
    assert rows[1][0] == '1' and rows[1][2] == 'false' and rows[1][4:] == ['low', '2025-05-01']
    assert rows[2][5] == '' and rows[4][2] == 'true' and rows[6][1] == 'say "hi", bob'
    with pytest.raises(ValueError):
        s.export('xml')


def run(db, *a):
    return subprocess.run([sys.executable, '-m', 'todo', '--db', db, *a], capture_output=True, text=True)


def test_cli(tmp_path):
    db = str(tmp_path / 'db.json')
    assert run(db, 'add', 'plain').returncode == 0
    assert run(db, 'add', 'hot', '--priority', 'high', '--due', '2025-01-10').returncode == 0
    assert run(db, 'add', 'meh', '--priority', 'low').returncode == 0
    r = run(db, 'add', 'bad', '--priority', 'x'); assert r.returncode == 2 and r.stderr
    r = run(db, 'add', 'bad', '--due', '2025-13-40'); assert r.returncode == 2 and r.stderr
    out = run(db, 'list', '--sort', 'priority').stdout.splitlines()
    assert out == ['  2 [ ] hot  !high  due 2025-01-10', '  1 [ ] plain', '  3 [ ] meh  !low']
    out = run(db, 'list', '--overdue', '--today', '2025-02-01').stdout.splitlines()
    assert out == ['  2 [ ] hot  !high  due 2025-01-10']
    assert run(db, 'list', '--overdue', '--today', '2025-01-10').stdout.strip() == ''
    e = [l for l in run(db, 'export', '--format', 'csv').stdout.splitlines() if l.strip()]
    assert e[0] == 'id,title,done,created,priority,due' and len(e) == 4
    assert len(json.loads(run(db, 'export', '--format', 'json').stdout)) == 3
