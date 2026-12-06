from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .money import round_cents


@dataclass
class Txn:
    date: date
    desc: str
    amount: Decimal          # positive = money in, negative = money out
    account: str
    category: str = 'uncategorized'


class Ledger:
    def __init__(self):
        self.txns = []

    def add(self, txn):
        if not isinstance(txn.amount, Decimal):
            raise TypeError('amount must be Decimal')
        self.txns.append(txn)
        return txn

    def balance(self, account=None, until=None):
        """Sum of amounts, optionally for one account and only up to and including the date `until`."""
        total = Decimal('0')
        for t in self.txns:
            if account is not None and t.account != account:
                continue
            if until is not None and not t.date < until:
                continue
            total += t.amount
        return round_cents(total)

    def transfer(self, src, dst, amount, on):
        """Move a positive amount from src to dst: two transactions with category 'transfer'."""
        if amount <= 0:
            raise ValueError('transfer amount must be positive')
        out = self.add(Txn(on, f'transfer to {dst}', -amount, src, 'transfer'))
        inc = self.add(Txn(on, f'transfer from {src}', amount, dst, 'transfer'))
        return out, inc

    def by_category(self):
        """Spending per category (expenses only, transfers excluded) as a list of (category, total),
        biggest spending first. Totals are positive numbers."""
        sums = {}
        for t in self.txns:
            if t.amount < 0 and t.category != 'transfer':
                sums[t.category] = sums.get(t.category, Decimal('0')) + t.amount
        return sorted(((c, round_cents(-v)) for c, v in sums.items()), key=lambda cv: cv[1])
