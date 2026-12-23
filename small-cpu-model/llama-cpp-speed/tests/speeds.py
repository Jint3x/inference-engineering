"""Rows of ask.jsonl as a table. "steady" is the speed at fixed costs per pass, so it doesn't depend on how busy the machine was"""
import json, sys
cost = lambda k: 61 + 5 * (k - 1) if k <= 2 else 66 + 15.7 * (k - 2)      # ms to check k tokens at once, official file
draft = float(sys.argv[2]) if len(sys.argv) > 2 else 14                   # ms per draft
for line in open("ask.jsonl").read().splitlines()[-int(sys.argv[1]):]:
    r = json.loads(line); out = []
    for k, v in r["rows"].items():
        d, a = v.get("drafted") or 0, v.get("accepted") or 0; passes = v["tokens"] - a
        ms = passes * (cost(1 + d / passes) + (draft if d else 0)) / v["tokens"]
        out.append(f"{k} {v['answer']:.1f}/{1000 / ms:.1f} ({a}/{d})")
    print(r["label"].ljust(26), " ".join(out))
