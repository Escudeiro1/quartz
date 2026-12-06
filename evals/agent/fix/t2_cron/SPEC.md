# cron.py — cron expression matcher

Write a pure-Python (standard library only) module `cron.py` in this directory with:

- `matches(expr: str, dt: datetime) -> bool` — does the minute `dt` (seconds ignored) match the expression?
- `next_fire(expr: str, after: datetime) -> datetime` — the earliest minute strictly after `after`
  (result has second=0, microsecond=0, same tzinfo as `after`, naive datetimes only need to be supported)
  that matches. Must return in well under 1 second for any valid expression, including rare ones like
  `0 0 29 2 *` (next 29 February) — if an expression can never fire (e.g. `0 0 31 2 *`) raise `ValueError`
  instead of looping forever.
- Invalid expressions raise `ValueError` (from both functions).

Expression format: 5 fields separated by whitespace: `minute hour day-of-month month day-of-week`.

| field | range | names |
|---|---|---|
| minute | 0-59 | |
| hour | 0-23 | |
| day of month | 1-31 | |
| month | 1-12 | JAN-DEC (case-insensitive) |
| day of week | 0-7 (0 and 7 are both Sunday) | SUN-SAT (case-insensitive) |

Each field is a comma-separated list of items; an item is `*`, a number/name `N`, a range `A-B` (A <= B,
names allowed in ranges, e.g. `MON-FRI`), optionally followed by a step `/S` (S >= 1) applied to `*` or to
a range: `*/15`, `10-30/5`. A step on a single number is invalid. Values out of range, empty items,
reversed ranges, step 0 and unknown names are invalid. Wrong number of fields is invalid.

Day rule (classic Vixie cron): if BOTH day-of-month and day-of-week are restricted (i.e. neither field is
exactly `*`), a day matches when EITHER field matches. If one of them is `*`, only the other one counts.
(A field like `*/1` counts as restricted.)

Macros (whole expression): `@yearly` / `@annually` = `0 0 1 1 *`, `@monthly` = `0 0 1 * *`,
`@weekly` = `0 0 * * 0`, `@daily` / `@midnight` = `0 0 * * *`, `@hourly` = `0 * * * *`.

Write your own tests too.
