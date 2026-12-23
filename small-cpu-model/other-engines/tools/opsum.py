"""Average the timing build's per-operation times for each graph run: opsum.py LOG. The drafter's graph is told apart by its markov step."""
import collections, re, sys
runs, now = [], collections.OrderedDict()
order = re.compile(r"^(\w+)\((.*?)\): (\d+) us")
kinds = collections.defaultdict(list)
cur = collections.Counter(); names = set()
def close():
    global cur, names
    if not cur: return
    kind = "draft" if any("draft_argmax" in n or "dflash_base" in n for n in names) else "kv" if any("dflash_kv_fused" in n for n in names) else "target"
    kinds[kind].append(cur); cur = collections.Counter(); names = set()
first = {"inp_embd", "dflash_kv_fused_target"}
for line in open(sys.argv[1], errors="replace"):
    m = order.match(line)
    if not m: continue
    op, name, us = m.group(1), m.group(2), int(m.group(3))
    if name.startswith("inp_embd") or (op == "MUL_MAT" and "fused_target" in name and "norm" not in name and not cur): close()
    names.add(name); cur[f"{op} {re.sub(r'[-0-9]+$', '', re.sub(r' .*', '', name))}"] += us
close()
for kind, runs in kinds.items():
    totals = sorted(sum(r.values()) for r in runs); mid = totals[len(totals)//2]
    runs = [r for r in runs if sum(r.values()) < 1.4*mid]   # leaves out prompt batches
    c = sum(runs, collections.Counter()); n = len(runs)
    print(f"{kind}: {n} runs, median {mid/1000:.2f} ms, mean {sum(c.values())/n/1000:.2f} ms")
    for k, v in c.most_common(16): print(f"   {v/n/1000:6.2f} ms  {k}")
