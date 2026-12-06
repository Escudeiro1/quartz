import argparse
import sys

from .store import Store


def main(argv=None):
    ap = argparse.ArgumentParser(prog='todo')
    ap.add_argument('--db', default='todo.json')
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('add'); a.add_argument('title')
    d = sub.add_parser('done'); d.add_argument('id', type=int)
    l = sub.add_parser('list'); l.add_argument('--all', action='store_true')
    args = ap.parse_args(argv)
    st = Store(args.db)
    if args.cmd == 'add':
        t = st.add(args.title)
        print(f'added {t.id}')
    elif args.cmd == 'done':
        try:
            st.done(args.id)
        except KeyError:
            print(f'no task {args.id}', file=sys.stderr)
            return 1
    elif args.cmd == 'list':
        for t in st.list(args.all):
            print(f'{t.id:>3} [{"x" if t.done else " "}] {t.title}')
    return 0
