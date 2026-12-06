import json, os, time
from datetime import datetime as DT
import pytest
import cron

CASES = json.load(open(os.path.join(os.path.dirname(__file__), 't2_expected.json')))


@pytest.mark.parametrize('expr,after,want', CASES)
def test_next_fire(expr, after, want):
    t0 = time.time()
    got = cron.next_fire(expr, DT.fromisoformat(after))
    assert got == DT.fromisoformat(want)
    assert time.time() - t0 < 1.0


@pytest.mark.parametrize('expr,dt,want', [
    ('0 12 13 * FRI', DT(2025, 6, 13, 12, 0), True),     # Friday 13th
    ('0 12 13 * FRI', DT(2025, 5, 13, 12, 0), True),     # 13th (Tuesday): dom OR dow
    ('0 12 13 * FRI', DT(2025, 5, 16, 12, 0), True),     # a Friday
    ('0 12 13 * FRI', DT(2025, 5, 14, 12, 0), False),
    ('0 12 * * FRI', DT(2025, 5, 13, 12, 0), False),
    ('0 12 13 * *', DT(2025, 5, 16, 12, 0), False),
    ('*/20 * * * *', DT(2025, 1, 1, 3, 40, 59), True),
    ('*/20 * * * *', DT(2025, 1, 1, 3, 41), False),
    ('0 0 * * 0', DT(2025, 1, 5), True), ('0 0 * * 7', DT(2025, 1, 5), True), ('0 0 * * SAT', DT(2025, 1, 5), False),
    ('@daily', DT(2025, 3, 3), True), ('@midnight', DT(2025, 3, 3, 0, 1), False), ('@annually', DT(2030, 1, 1), True),
    ('0 0 * Dec *', DT(2025, 12, 9), True), ('1,2,3 * * * *', DT(2025, 1, 1, 0, 2), True),
])
def test_matches(expr, dt, want):
    assert cron.matches(expr, dt) is want


@pytest.mark.parametrize('expr', ['* * * *', '* * * * * *', '60 * * * *', '* 24 * * *', '* * 0 * *', '* * 32 * *',
    '* * * 13 *', '* * * * 8', '5/2 * * * *', '*/0 * * * *', '10-5 * * * *', '1,,2 * * * *', '* * * FOO *',
    '* * * * MON-FOO', 'a * * * *', '', '@sometimes', '-1 * * * *', '*/x * * * *'])
def test_invalid(expr):
    with pytest.raises(ValueError):
        cron.next_fire(expr, DT(2025, 1, 1))
    with pytest.raises(ValueError):
        cron.matches(expr, DT(2025, 1, 1))


def test_never_fires():
    t0 = time.time()
    with pytest.raises(ValueError):
        cron.next_fire('0 0 31 2 *', DT(2025, 1, 1))
    with pytest.raises(ValueError):
        cron.next_fire('0 0 30 2 *', DT(2025, 1, 1))
    assert time.time() - t0 < 2.0
