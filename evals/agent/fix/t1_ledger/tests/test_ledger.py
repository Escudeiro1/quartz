from datetime import date
from decimal import Decimal as D

import pytest

from ledger import Ledger, Txn, parse_amount, round_cents, fmt, monthly_summary, load_csv


def test_parse_amount():
    assert parse_amount('1,234.50') == D('1234.50')
    assert parse_amount('-12') == D('-12')
    assert parse_amount('(3.00)') == D('-3.00')
    assert parse_amount('$5') == D('5')


def test_round_half_up():
    assert round_cents(D('2.345')) == D('2.35')
    assert round_cents(D('2.344')) == D('2.34')
    assert fmt(D('-1234.5')) == '-1,234.50'


def make():
    L = Ledger()
    L.add(Txn(date(2025, 1, 5), 'salary', D('3000'), 'checking', 'salary'))
    L.add(Txn(date(2025, 1, 6), 'rent', D('-1200'), 'checking', 'housing'))
    L.add(Txn(date(2025, 1, 7), 'food', D('-80.25'), 'checking', 'food'))
    L.add(Txn(date(2025, 2, 3), 'food', D('-60'), 'card', 'food'))
    L.transfer('checking', 'savings', D('500'), date(2025, 2, 1))
    return L


def test_balance():
    L = make()
    assert L.balance() == D('1659.75')
    assert L.balance('checking', until=date(2025, 1, 6)) == D('1800.00')
    assert L.balance('savings') == D('500.00')


def test_by_category():
    assert make().by_category() == [('housing', D('1200.00')), ('food', D('140.25'))]


def test_monthly():
    rows = monthly_summary(make(), 2025)
    assert len(rows) == 12 and rows[0]['month'] == 1
    assert rows[0] == {'month': 1, 'income': D('3000.00'), 'expense': D('1280.25'), 'net': D('1719.75')}
    assert rows[1]['expense'] == D('60.00') and rows[1]['income'] == D('0.00')


def test_csv(tmp_path):
    p = tmp_path / 'x.csv'
    p.write_text('date,description,amount,account,category\n'
                 '2025-03-14,"coffee, large",(4.50),card,food\n'
                 '2025-03-15,refund,"1,000.00",card,\n')
    L = Ledger()
    assert load_csv(p, L) == 2
    assert L.txns[0].date == date(2025, 3, 14) and L.txns[0].desc == 'coffee, large'
    assert L.txns[0].amount == D('-4.50')
    assert L.txns[1].category == 'uncategorized' and L.balance() == D('995.50')
