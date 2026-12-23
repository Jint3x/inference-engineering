"""Tries drafting rules on recorded drafts (one draft per position of the final text), with a cost model from pass_times"""
import sys, re, itertools
D = 16.5                                                        # ms per draft, with updating the drafter
T = lambda k, depth: 52 + 2.7 * depth / 1000 + (k - 1) * (16 + .35 * depth / 1000)
talks = []
for line in open("/tmp/dump.txt"):
    w = line.split()
    if w[0] == "P": talks.append({"prompt": [int(x) for x in w[1:]], "rows": []})
    else: talks[-1]["rows"].append((int(w[1]), int(w[2]), [int(x) for x in w[3::2]], [float(x) for x in w[4::2]]))
names = ["code", "think", "prose", "chat", "edit", "agent2.4k", "agent4.5k", "agent5.3k", "agent7.2k"]
talks = [t for t in talks if len(t["rows"]) > 20]
def lookup(seq, n_min, n_max=24):
    """the longest earlier copy of the last tokens: position after it and its length"""
    last = seq[-1]; best = (0, -1)
    for at in range(len(seq) - 2, max(-1, len(seq) - 40000), -1):
        if seq[at] == last:
            n = 1
            while n < n_max and at - n >= 0 and seq[at - n] == seq[-1 - n]: n += 1
            if n > best[0]: best = (n, at + 1)
            if n >= n_max: break
    return best if best[0] >= n_min else (0, -1)
def recent(seq, n):
    """the most recent earlier copy of the last n tokens"""
    key = seq[-n:]; last = seq[-1]
    for at in range(len(seq) - 2, n - 2, -1):
        if seq[at] == last and seq[at - n + 1: at + 1] == key: return at + 1
    return -1
def with_recent(n, m, other):
    def rule(seq, row, s, depth):
        at = recent(seq, n)
        if at > 0:
            g = seq[at: at + m]
            if len(g) >= 2: return g, 0
        return other(seq, row, s, depth)
    return rule
def run(talk, rule):
    rows = talk["rows"]; out = [r[1] for r in rows]; seq = list(talk["prompt"])
    if seq[-1:] != out[:1]: seq.append(out[0])
    base = len(seq); i = ms = 0; state = {"value": 45., "ema": 1., "drafts": 0, "hit": 0, "sent": 0}
    while i < len(rows) - 9:
        guess, cost = rule(seq[:base + i], rows[i], state, rows[i][0])
        hits = 0
        while hits < len(guess) and i + 1 + hits < len(out) and out[i + 1 + hits] == guess[hits]: hits += 1
        t = T(1 + len(guess), rows[i][0]) + cost; ms += t
        state["hit"] += hits; state["sent"] += len(guess); state["last"] = (len(guess), hits, cost)
        state["value"] = .9 * state["value"] + .1 * t / (hits + 1)
        seq += out[i + 1: i + 2 + hits]; i += hits + 1
    return 1000 * i / ms, state
def none(seq, row, s, depth): return [], 0
def chain(first, rest, most=7):
    def rule(seq, row, s, depth):
        p, g = 1., []
        for tok, c in list(zip(row[2], row[3]))[:most]:
            p *= c
            if p < (first if not g else rest): break
            g.append(tok)
        return g, D
    return rule
def oracle(seq, row, s, depth): return [], 0
def with_lookup(n_min, m, other, long=16):
    def rule(seq, row, s, depth):
        n, at = lookup(seq, n_min)
        if n: 
            g = seq[at: at + (m if n < long else 2 * m)]
            if g: return g, 0
        return other(seq, row, s, depth)
    return rule
def rest(rule, need, pause):
    """no draft for a while when drafts brought less than they cost"""
    def r(seq, row, s, depth):
        if "last" in s and s["last"][2]:
            k, h, c = s["last"]; s["ema"] = .8 * s["ema"] + .2 * (h * T(1, depth) / (c + T(1 + k, depth) - T(1, depth)))
        if s.get("wait", 0) > 0: s["wait"] -= 1; s["last"] = (0, 0, 0); return [], 0
        if s["ema"] < need: s["wait"] = pause; s["ema"] = need + .15; s["last"] = (0, 0, 0); return [], 0
        return rule(seq, row, s, depth)
    return r
rules = {"none": none, "0.45": chain(.45, .45)}
for n, m, l in ((5, 7, 16), (6, 5, 16), (6, 7, 12), (6, 7, 16), (6, 7, 24), (7, 7, 16), (8, 5, 12), (8, 7, 12), (10, 7, 20)): rules[f"lookup {n}x{m} long {l}"] = with_lookup(n, m, chain(.45, .45), l)
rules["recent 6x7"] = with_recent(6, 7, chain(.45, .45)); rules["recent 6x5"] = with_recent(6, 5, chain(.45, .45))
rules["recent 6x7 alone"] = with_recent(6, 7, none)
for a, b in ((1., 8), (.9, 8), (1., 4), (.8, 16)): rules[f"0.45, rests {a} x{b}"] = rest(chain(.45, .45), a, b)
if __name__ == "__main__":
    print(" " * 22 + "".join(n.rjust(16) for n in names[:len(talks)]) + "   mean of agent, of all")
    for name, rule in rules.items():
        res = [run(t, rule) for t in talks]
        hm = lambda v: len(v) / sum(1 / x for x in v) if v else 0
        print(name.ljust(22) + "".join(f"{r[0]:.1f} ({r[1]['hit']}/{r[1]['sent']})".rjust(16) for r in res) + f"   {hm([r[0] for r in res[5:]]):.1f}  {hm([r[0] for r in res]):.1f}")
