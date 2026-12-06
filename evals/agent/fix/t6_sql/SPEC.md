# minisql.py — a small SQL SELECT engine

Write `minisql.py` (pure Python, standard library only, and do NOT use the sqlite3 module) providing

```python
def query(sql: str, tables: dict[str, list[dict]]) -> list[tuple]
```

`tables` maps a table name to its rows (dicts from column name to value: `int`, `float`, `str` or `None` for NULL).
All rows of a table have the same keys. Returns the result rows as tuples. The results must be the same as
SQLite gives for the same query on the same data (values and, when ORDER BY is given, order).
Raise `ValueError` for syntax errors, unknown tables/columns, ambiguous unqualified columns.

Supported grammar (keywords case-insensitive, identifiers case-sensitive, string literals in single quotes with
`''` as an escaped quote):

```
SELECT [DISTINCT] select_list
FROM table [AS] [alias] { [INNER] JOIN table [AS] [alias] ON expr | LEFT [OUTER] JOIN table [AS] [alias] ON expr }
[WHERE expr]
[GROUP BY expr {, expr}]
[HAVING expr]
[ORDER BY expr [ASC|DESC] {, expr [ASC|DESC]}]
[LIMIT n [OFFSET m]]
```

- `select_list`: `*`, or expressions each with an optional `[AS] name`. With joins `*` returns all columns of all
  tables in FROM/JOIN order.
- Expressions: integer/float/string literals, `NULL`, column refs (`col` or `alias.col` / `table.col`),
  `+ - *` (no division), unary minus, parentheses, comparisons `= != <> < <= > >=`, `AND OR NOT`,
  `IS NULL`, `IS NOT NULL`, `BETWEEN a AND b`, `IN (v1, v2, ...)`, `LIKE` (`%` and `_`, case-insensitive for
  ASCII letters, like SQLite), and the functions `LOWER(x)`, `UPPER(x)`, `LENGTH(x)`, `ABS(x)`, `COALESCE(a, b, ...)`.
- Aggregates: `COUNT(*)`, `COUNT(expr)`, `COUNT(DISTINCT expr)`, `SUM`, `AVG`, `MIN`, `MAX` — usable in SELECT,
  HAVING and ORDER BY. Without GROUP BY an aggregate query returns exactly one row.
- ORDER BY may refer to a select-list alias or to an expression.
- SQL NULL semantics (three-valued logic): comparisons with NULL are NULL; WHERE/HAVING/ON keep only TRUE rows;
  aggregates skip NULLs; `SUM`/`AVG`/`MIN`/`MAX` of no non-NULL values is NULL, `COUNT` is 0; in ORDER BY NULLs sort
  first ascending (last descending), as SQLite does. `SUM` of integers is an integer; `AVG` is a float.
- Comparisons between numbers and strings follow SQLite: any number is less than any string.
- Arithmetic with NULL gives NULL. Integer arithmetic stays integer.

Write your own tests too (you may use sqlite3 inside your tests to check your engine).
