# Feature request for the todo app

Extend the app (keep everything that works today working, and keep the existing tests passing):

1. **Priority**: every task has `priority`, one of `"low"`, `"med"`, `"high"` (default `"med"`).
   `Store.add(title, priority="med", due=None)`; an invalid priority raises `ValueError`.
2. **Due date**: optional `due` (a `datetime.date`, or `None`). It is stored in the JSON file as an ISO string
   `"YYYY-MM-DD"` (or null) and is a `datetime.date` on the `Task` object after loading.
3. **Old database files** written by the current version (tasks without `priority`/`due`) must still load:
   missing priority -> `"med"`, missing due -> `None`.
4. `Store.list(include_done=False, sort="created", overdue_on=None)`:
   - `sort="created"`: by id ascending; `sort="priority"`: high, med, low, ties by id; `sort="due"`: by due date
     ascending, tasks without a due date last, ties by id. Anything else raises `ValueError`.
   - `overdue_on=<date>`: only tasks that are not done and have `due < overdue_on`.
5. `Store.export(fmt)`: `fmt="json"` returns a JSON string with a list of all tasks (including done ones), each an
   object with exactly the keys `id, title, done, created, priority, due` (due as ISO string or null);
   `fmt="csv"` returns CSV text with the header row `id,title,done,created,priority,due` and one row per task
   (done as `true`/`false`, empty due when none), proper CSV quoting for titles containing commas/quotes.
   Other formats raise `ValueError`.
6. **CLI**: `add TITLE [--priority low|med|high] [--due YYYY-MM-DD]` (invalid values -> exit code 2 with a
   message on stderr, nothing added); `list [--all] [--sort created|priority|due] [--overdue] [--today YYYY-MM-DD]`
   (`--overdue` uses `--today` if given, else the real date); list lines become
   `f'{id:>3} [{x or space}] {title}'` followed by `  !high` / `  !low` for non-med priorities and `  due YYYY-MM-DD`
   when a due date is set (in that order); `export --format json|csv` prints the export to stdout.

Add tests for the new features.
