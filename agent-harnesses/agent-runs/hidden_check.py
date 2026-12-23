"""Run a task's hidden check in the current folder: python3 hidden_check.py CHECK.py

A check is a file with functions named check_..., which raise an error when something is wrong. The last line printed is JSON
with the result. This runs the agent's code, so it runs as the agent's user, after the agent has stopped.
"""
import json, sys, traceback
from pathlib import Path


def main():
    sys.path.insert(0, ".")
    source, failed, names = Path(sys.argv[1]).read_text(), [], []
    space = {"__name__": "check"}
    names = [line[4:line.index("(")] for line in source.splitlines() if line.startswith("def check_")]
    try:
        exec(compile(source, "check.py", "exec"), space)
    except BaseException:  # usually the agent's code can't be imported
        traceback.print_exc()
        failed = names
    else:
        for name in names:
            try:
                space[name]()
            except BaseException:
                traceback.print_exc()
                failed.append(name)
    text = f"{len(names) - len(failed)} of {len(names)} passed"
    if failed:
        text += ", failed: " + ", ".join(name.removeprefix("check_").replace("_", " ") for name in failed)
    print("\n" + json.dumps({"solved": not failed, "check": text}))


main()
