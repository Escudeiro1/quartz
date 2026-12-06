from decimal import Decimal

from .money import round_cents


def monthly_summary(ledger, year):
    """12 dicts (January first): {'month': 1..12, 'income': >=0, 'expense': >=0, 'net': income-expense}.
    Transfers between accounts are neither income nor expense."""
    rows = [{'month': m + 1, 'income': Decimal('0'), 'expense': Decimal('0')} for m in range(12)]
    for t in ledger.txns:
        if t.date.year != year or t.category == 'transfer':
            continue
        r = rows[t.date.month % 12]
        if t.amount >= 0:
            r['income'] += t.amount
        else:
            r['expense'] -= t.amount
    for r in rows:
        r['income'], r['expense'] = round_cents(r['income']), round_cents(r['expense'])
        r['net'] = r['income'] - r['expense']
    return rows
