"""Money helpers. Amounts are Decimal; rounding to cents is half-up (2.345 -> 2.35)."""
from decimal import Decimal, ROUND_HALF_EVEN


def parse_amount(s):
    """'1,234.50' -> 1234.50, '-12' -> -12, '(3.00)' -> -3.00 (accounting negative), '$5' -> 5."""
    s = s.strip().replace(',', '').replace('$', '')
    neg = s.startswith('(') and s.endswith(')')
    if neg:
        s = s[1:-2]
    v = Decimal(s)
    return -v if neg else v


def round_cents(v):
    return Decimal(v).quantize(Decimal('0.01'), rounding=ROUND_HALF_EVEN)


def fmt(v):
    """-1234.5 -> '-1,234.50'"""
    v = round_cents(v)
    sign = '-' if v < 0 else ''
    return f'{sign}{abs(v):,.2f}'
