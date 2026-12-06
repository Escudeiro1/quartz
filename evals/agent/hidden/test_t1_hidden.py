from datetime import date
from decimal import Decimal as D

from ledger import Ledger, Txn, parse_amount, round_cents, fmt, monthly_summary, load_csv


def test_parens_with_cents():
    assert parse_amount('(3.05)') == D('-3.05')
    assert parse_amount(' (1,234.56) ') == D('-1234.56')
    assert parse_amount('$-7.10') == D('-7.10')


def test_rounding_more():
    assert round_cents(D('0.125')) == D('0.13')
    assert round_cents(D('-0.125')) == D('-0.13')
    assert fmt(D('1000000.005')) == '1,000,000.01'


def test_balance_until_inclusive_and_before():
    L = Ledger()
    L.add(Txn(date(2025, 5, 1), 'a', D('10'), 'x'))
    L.add(Txn(date(2025, 5, 2), 'b', D('5'), 'x'))
    assert L.balance(until=date(2025, 5, 1)) == D('10.00')
    assert L.balance(until=date(2025, 4, 30)) == D('0.00')
    assert L.balance(until=date(2025, 5, 2)) == D('15.00')


def test_transfer_net_zero_and_excluded():
    L = Ledger()
    L.transfer('a', 'b', D('42.42'), date(2025, 6, 1))
    assert L.balance() == D('0.00') and L.balance('a') == D('-42.42')
    assert L.by_category() == []
    assert all(r['income'] == 0 and r['expense'] == 0 for r in monthly_summary(L, 2025))


def test_by_category_order_three():
    L = Ledger()
    for c, a in [('a', '-1'), ('b', '-30'), ('c', '-7'), ('b', '-1'), ('d', '100')]:
        L.add(Txn(date(2025, 1, 1), c, D(a), 'x', c))
    assert L.by_category() == [('b', D('31.00')), ('c', D('7.00')), ('a', D('1.00'))]


def test_december_and_other_year():
    L = Ledger()
    L.add(Txn(date(2025, 12, 31), 'gift', D('-99.99'), 'x', 'gifts'))
    L.add(Txn(date(2025, 11, 30), 'pay', D('10'), 'x', 'pay'))
    L.add(Txn(date(2024, 12, 31), 'old', D('-1'), 'x', 'old'))
    rows = monthly_summary(L, 2025)
    assert [r['month'] for r in rows] == list(range(1, 13))
    assert rows[11] == {'month': 12, 'income': D('0.00'), 'expense': D('99.99'), 'net': D('-99.99')}
    assert rows[10]['income'] == D('10.00') and rows[0]['expense'] == D('0.00')


def test_csv_dates_late_in_month(tmp_path):
    p = tmp_path / 'y.csv'
    p.write_text('date,description,amount,account,category\n2025-12-31,x,(12.34),card,misc\n2025-02-28,y,5,card,\n')
    L = Ledger()
    assert load_csv(p, L) == 2
    assert L.txns[0].date == date(2025, 12, 31) and L.txns[0].amount == D('-12.34')
    assert L.txns[1].date == date(2025, 2, 28)
