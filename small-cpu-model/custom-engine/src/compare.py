"""Compares engine programs fairly: they take turns, because the memory speed of a container changes by the minute.

compare.py [--rounds 4] [--prompts ../data/prompts.bin] [--only 0] [--new 128] LABEL=PROGRAM [LABEL=PROGRAM ...]

PROGRAM may start with settings, such as "new=DRAFT=../out/draft3.mcq ./bench". The files come from MODEL, SMALL and DRAFT.
Prints tokens/s one by one and with guesses, each against the first program in the same round, and whether the
answers are the same words.
"""
import argparse
import os
import re
import shlex
import statistics
import subprocess
import tempfile

LINE = re.compile(r"^all: ([\d.]+) tokens/s with guesses, ([\d.]+) one by one", re.M)


def run(command, options):
    """One start of the engine. Returns tokens/s with guesses, tokens/s one by one, and the answers' tokens."""
    words = shlex.split(command)
    settings = {}
    while "=" in words[0]:
        key, value = words.pop(0).split("=", 1)
        settings[key] = value
    model, small, draft = (settings.get(k, os.environ.get(k)) for k in ("MODEL", "SMALL", "DRAFT"))
    with tempfile.NamedTemporaryFile() as answers:
        env = dict(os.environ, OUT=answers.name, **settings)
        if options.only is not None:
            env["ONLY"] = str(options.only)
        out = subprocess.run([*words, model, small, "answer", options.prompts, str(options.new), draft,
                              small + "/drafter.safetensors"], env=env, capture_output=True, text=True)
        found = LINE.search(out.stdout)
        if not found:
            raise SystemExit(f"{command} failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
        return float(found[1]), float(found[2]), answers.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--prompts", default="../data/prompts.bin")
    parser.add_argument("--only", help="numbers of the requests, such as 0,2")
    parser.add_argument("--new", type=int, default=128)
    parser.add_argument("programs", nargs="+", metavar="LABEL=PROGRAM")
    options = parser.parse_args()
    programs = [p.split("=", 1) for p in options.programs]
    results = {label: [] for label, _ in programs}
    for turn in range(options.rounds):
        for label, command in programs if turn % 2 == 0 else reversed(programs):
            results[label].append(run(command, options))
            print(f"round {turn + 1}  {label:12} {results[label][-1][0]:6.1f} with guesses  {results[label][-1][1]:6.1f} one by one", flush=True)
    first = results[programs[0][0]]
    print("\nmedian over the rounds (in brackets: median of the ratios to the first program in the same round)")
    for label, runs in results.items():
        parts = []
        for k, name in enumerate(("with guesses", "one by one")):
            ratio = statistics.median(r[k] / f[k] for r, f in zip(runs, first))
            parts.append(f"{statistics.median(r[k] for r in runs):6.1f} {name} ({ratio:.3f}x)")
        same = sum(r[2] == first[0][2] for r in runs)
        print(f"{label:12} {'   '.join(parts)}   same answer as the first run: {same} of {len(runs)}")


if __name__ == "__main__":
    main()
