import subprocess, sys
from todo.store import Store


def test_add_done_list(tmp_path):
    s = Store(str(tmp_path / 'db.json'))
    a = s.add('write report'); b = s.add('call bob')
    s.done(a.id)
    assert [t.title for t in s.list()] == ['call bob']
    assert len(Store(str(tmp_path / 'db.json')).list(include_done=True)) == 2


def test_cli(tmp_path):
    db = str(tmp_path / 'db.json')
    run = lambda *a: subprocess.run([sys.executable, '-m', 'todo', '--db', db, *a], capture_output=True, text=True)
    assert run('add', 'x').stdout.strip() == 'added 1'
    assert 'x' in run('list').stdout
    assert run('done', '7').returncode == 1
