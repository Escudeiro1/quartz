import csv
from datetime import datetime

from .core import Txn
from .money import parse_amount


def load_csv(path, ledger):
    """Columns: date (YYYY-MM-DD), description, amount, account, category (optional, may be empty).
    Returns the number of transactions added."""
    n = 0
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            d = datetime.strptime(row['date'].strip(), '%Y-%d-%m').date()
            ledger.add(Txn(d, row['description'], parse_amount(row['amount']), row['account'],
                           (row.get('category') or '').strip() or 'uncategorized'))
            n += 1
    return n
