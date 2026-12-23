import argparse
import json

from .store import Store


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jobq")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="add a job")
    add.add_argument("name")
    add.add_argument("payload", nargs="?", default="null", help="JSON")
    listing = commands.add_parser("list", help="print all jobs")
    for command in (add, listing):
        command.add_argument("--db", required=True)
    options = parser.parse_args(argv)

    store = Store(options.db)
    try:
        if options.command == "add":
            print(store.enqueue(options.name, json.loads(options.payload)))
        else:
            for job in store.list():
                print(json.dumps(job))
    finally:
        store.close()
    return 0
