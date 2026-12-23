"""Replays recorded drafts (drafts.cpp) with different rules for how many guesses to check. pace.py COST_1 .. COST_8 DRAFT_MS FILE.."""
import sys
import numpy as np

cost = [0] + [float(x) for x in sys.argv[1:9]]
draft_ms = float(sys.argv[9])
names = sys.argv[10:]


def load(name):
    a = np.fromfile(name, np.int32)
    n_prompt, n, k, n_all = a[:4]
    a = a[4:]
    return a[n_prompt:n_all], a[n_all:n_all + n * k].reshape(n, k), a[n_all + n * k:n_all + 2 * n * k].view(np.float32).reshape(n, k)


def replay(rec, rule):
    """rule(sure) -> guesses to check. Returns words, passes, checked, ms."""
    words, guess, sure = rec
    i = passes = checked = 0
    ms = 0.0
    n = len(guess)
    while i < n:
        m = rule(sure[i])
        k = 0
        while k < m and i + k + 1 <= n and guess[i, k] == words[i + k + 1]:
            k += 1
        ms += cost[m + 1] + draft_ms
        i += k + 1
        passes += 1
        checked += m
    return i, passes, checked, ms


def rate_rule(power=1.0, shift=0.0):
    def rule(s):
        p = e = 1.0
        best, take = 1 / (cost[1] + draft_ms), 0
        for k in range(len(s)):
            p *= min(1.0, s[k] ** power + shift)
            e += p
            r = e / (cost[k + 2] + draft_ms)
            if r > best:
                best, take = r, k + 1
        return take
    return rule


def threshold(t, product=False):
    def rule(s):
        p, k = 1.0, 0
        while k < len(s):
            p = p * s[k] if product else s[k]
            if p < t:
                break
            k += 1
        return k
    return rule


recs = {f.split("/")[-1][:-4]: load(f) for f in names}
print("how often a guess is right (given the ones before are) against what the drafter says")
for name, (w, g, s) in recs.items():
    ok = np.array([[g[i, k] == w[i + k + 1] if i + k + 1 < len(w) else False for k in range(7)] for i in range(len(g))])
    line = []
    for k in range(7):
        m = ok[:, :k].all(1)
        line.append(f"{ok[m, k].mean():.2f}/{s[m, k].mean():.2f}")
    print(f"{name:4}", "  ".join(line))
rules = {"never": lambda s: 0, "all 7": lambda s: 7}
rules |= {f"stop below {t}": threshold(t) for t in (0.3, 0.45, 0.6)}
rules |= {f"stop at product {t}": threshold(t, True) for t in (0.2, 0.3, 0.4, 0.5)}
rules |= {f"best rate, power {p}": rate_rule(p) for p in (1.0, 0.8, 0.6, 0.4)}
print(f"{'tokens/s':28}", "".join(f"{n:>8}" for n in recs), "    all")
for label, rule in rules.items():
    c = {n: replay(r, rule) for n, r in recs.items()}
    never = lambda n, r: r[0] / (r[0] * cost[1]) * 1e3
    speeds = [1e3 * r[0] / (r[3] - (draft_ms * r[1] if label == "never" else 0)) for r in c.values()]
    print(f"{label:28}", "".join(f"{x:8.1f}" for x in speeds), f"{len(speeds) / sum(1 / x for x in speeds):8.1f}", "  words per pass", " ".join(f"{r[0] / r[1]:.2f}" for r in c.values()))
