"""Replays recorded answers (rec.cpp) under different guessing policies. Time is in passes with one word: the cost table is the engine's (lookup.h), a draft costs DRAFT."""
import sys, numpy as np, json
from collections import defaultdict
C = [0, 1, 1.46, 1.78, 2.12, 2.47, 2.78, 3.08, 3.28, 3.6, 3.9]; DRAFT, FEED = 0.22, 0.05
import re, os
def table(f): return {int(m[1]): float(m[2]) for m in re.finditer(r"(\d+) words:\s+([\d.]+) ms", open(f).read())}
A, B = table("res/stairs600.txt"), table("res/stairs3000.txt"); KNOWS = 0
def real(M, n):   # measured with stairs.cpp, between and beyond the two contexts on a line
    a = np.interp(M, list(A), list(A.values())) + max(0, M - 16) * 12; b = np.interp(M, list(B), list(B.values())) + max(0, M - 16) * 14; return (a + (b - a) * (n - 600) / 2400) / 36.1
def shape(M, n): return real(M, n) if KNOWS else old_shape(M, n)
def old_shape(M, n): return (C[M] if M <= 10 else C[10] + 0.25 * (M - 10)) + n * (1.6e-5 + 0.8e-5 * M)
R = np.dtype([("t", "i4"), ("g", "i4", 7), ("sure", "f4", 7), ("ci", "i4", (7, 48)), ("cs", "f4", (7, 48)), ("ti", "i4", 32), ("tz", "f4", 32)])
def load(f):
    raw = open(f, "rb").read(); np0, n = np.frombuffer(raw, "i4", 2); prompt = np.frombuffer(raw, "i4", np0, 8).tolist(); r = np.frombuffer(raw, R, -1, 8 + 4 * np0); ans = r["t"].tolist() + [int(r["ti"][-1][0])]
    end = next((i for i, t in enumerate(ans) if t in (1, 130073)), len(ans)); return prompt, r[:end], ans[:end + 1]
class Look:   # the engine's lookup: latest place with the same 4 words. longest: of all places, the one with the longest match (recent first)
    def __init__(s, mode="last", old=()): s.mode = mode; s.text = []; s.at = -1; s.len = 0; s.idx = defaultdict(list); s.right = [.45, .6, .8, .9, .96]; [s.push(t) for t in old]
    kind = staticmethod(lambda n: 0 if n < 6 else 1 if n < 9 else 2 if n < 16 else 3 if n < 32 else 4)
    def back(s, p, i, top=64):
        n = 0
        while n < top and p - n >= 0 and s.text[p - n] == s.text[i - n]: n += 1
        return n
    def push(s, t):
        x = s.text; x.append(t); i = len(x) - 1
        if s.at >= 0 and x[s.at + 1] == t: s.at += 1; s.len += 1
        else: s.at = -1; s.len = 0
        if i < 3: return
        k = tuple(x[i - 3:i + 1]); ps = s.idx[k]
        if ps and (s.at < 0 or s.mode == "longest"):
            if s.mode == "last": n = s.back(ps[-1], i); p = ps[-1]
            else: n, p = max((s.back(p, i), p) for p in ps[-24:])
            if s.mode == "last" or n > s.len or s.at < 0:
                if n >= 4: s.at, s.len = p, n
        ps.append(i)
    def guess(s, most): return [] if s.at < 0 else s.text[s.at + 1:s.at + 1 + most]
    def sure(s): return 0 if s.at < 0 else s.right[s.kind(s.len)]
    def seen(s, was, checked, hits):
        k = s.kind(was)
        for i in range(min(checked, hits + 1)): s.right[k] += .03 * ((i < hits) - s.right[k])
        s.right[k] = min(s.right[k], .99)
def pick(sure, n, extra):
    p = e = 1; best = 1 / (shape(1, n) + extra); take = 0
    for k, q in enumerate(sure, 1):
        p *= q; e += p; r = e / (shape(k + 1, n) + extra)
        if r > best: best, take = r, k
    return take, best
def run(rec, copy="last", old=(), draft=True, reuse=False, oracle=False, most=24, tree=False, cal=None, wide=None):
    prompt, r, ans = rec; L = Look(copy or "last", old); [L.push(t) for t in prompt]; i = 0; T = 0.; passes = 0; copied = 0; skipped = 0; left = None; N = len(r); chance = 0
    while i < N:
        L.push(ans[i]); n0 = len(prompt) + i; true = ans[i + 1:i + 1 + 64]; was = L.len; g = None; extra = 0
        if copy and L.at >= 0:
            c = L.guess(most); m, rate = pick([L.sure()] * len(c), n0, 0)
            if oracle: m = next((k for k, (a, b) in enumerate(zip(c, true)) if a != b), min(len(c), len(true)))
            if m > 0 and (rate * shape(1, n0) > 1.5 or oracle): g = c[:m]; kind = "copy"
        if g is None and draft:
            kind = "draft"; extra = DRAFT
            if reuse and left and len(left[0]): cg, cs = left; extra = 0; skipped += 1
            else: cg = r["g"][i].tolist(); cs = r["sure"][i].tolist()
            if cal: cs = [cal[min(9, int(q * 10))] for q in cs]
            m, _ = pick(cs, n0, extra)
            if oracle: m = next((k for k, (a, b) in enumerate(zip(cg, true)) if a != b), 7)
            g = cg[:m]
        if g is None: g = []; kind = "none"
        k = 0
        while k < len(g) and k < len(true) and g[k] == true[k]: k += 1
        left = None
        if kind == "draft" and reuse:
            nxt = true[k] if k < len(true) else None
            if k == len(g) and len(cg) > k and cg[k] == nxt: left = (cg[k + 1:], cs[k + 1:])
        T += real(len(g) + 1, n0) + extra + (FEED if draft else 0); passes += 1
        if kind == "copy": L.seen(was, len(g), k); copied += k
        for t in ans[i + 1:i + 1 + k]: L.push(t)
        i += k + 1
    return i / T, i / passes, copied, skipped
if __name__ == "__main__":
    names = sys.argv[1:] or [f"p{q}" for q in range(5)] + [f"a{q}" for q in range(3)]; recs = {}
    for n in names:
        try: recs[n] = load("rec_out/" + n)
        except Exception as e: print(n, e)
    import collections
    b = collections.defaultdict(list)
    for p, r, a in recs.values():
        for i in range(len(r) - 8):
            for k in range(7):
                if k and r["g"][i][k - 1] != a[i + k]: break
                b[min(9, int(r["sure"][i][k] * 10))].append(r["g"][i][k] == a[i + 1 + k])
    cal = [float(np.mean(b[k])) if b[k] else (k + .5) / 10 for k in range(10)]; print("right by stated chance:", [f"{x:.2f}" for x in cal], [len(b[k]) for k in range(10)])
    def show(title, **o): print(f"{title:34}", "  ".join(f"{n} {run(x, **o)[0]:.2f}" for n, x in recs.items()), "  mean %.3f" % np.mean([run(x, **o)[0] for x in recs.values()]))
    show("no guesses", copy=None, draft=False); show("copy only", draft=False); show("drafter only", copy=None); show("engine now"); show("recalibrated chances", cal=cal); show("knows what is right (limit)", oracle=True); show("go on with unchecked guesses", reuse=True)
    show("copy the longest match", copy="longest"); show("bursts up to 64", most=64); show("bursts up to 12", most=12)
    agents = [load("rec_out/" + n) for n in ("a0", "a1", "a2") if n in recs]
    for n, x in recs.items():
        old = [t for m, (p, r, a) in recs.items() if m != n for t in p + a]
        print(f"earlier conversations too, {n}: {run(x)[0]:.3f} -> {run(x, old=old)[0]:.3f}, longest {run(x, old=old, copy='longest')[0]:.3f}")
    # second candidate at the first place, and after a wrong guess
    f = s = t = 0; al = sh = rj = 0
    for p, r, a in recs.values():
        for i in range(len(r) - 9):
            o = np.argsort(-r["cs"][i][0]); c = r["ci"][i][0][o]; f += c[0] == a[i + 1]; s += c[1] == a[i + 1]; t += 1
            g = r["g"][i]; k = 0
            while k < 7 and g[k] == a[i + 1 + k]: k += 1
            if k < 6: rj += 1; al += g[k + 1] == a[i + 2 + k]; sh += g[k] == a[i + 2 + k]
    print(f"first guess right {f/t:.3f}, second candidate instead {s/t:.3f}; after a wrong guess ({rj}): the next one right all the same {al/rj:.3f}, the wrong word one place later {sh/rj:.3f}")
    print("second candidate when the first is doubtful:")
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01)):
        z = [(r["ci"][i][0][np.argsort(-r["cs"][i][0])[1]] == a[i + 1], r["g"][i][0] == a[i + 1]) for p, r, a in recs.values() for i in range(len(r) - 9) if lo <= r["sure"][i][0] < hi]; print(f"  stated chance {lo} to {hi}: {len(z)} places, first {np.mean([x[1] for x in z]):.2f}, second {np.mean([x[0] for x in z]):.2f}")
    # sampling: how often the first guess is accepted
    def soft(z, T): e = np.exp((z - z.max()) / T); return e / e.sum()
    rng = np.random.default_rng(0)
    for T in (0.6, 0.8, 1.0):
        A = []; 
        for p, r, a in recs.values():
            for i in range(0, len(r) - 1, 2):
                P = dict(zip(r["ti"][i].tolist(), soft(r["tz"][i].astype(float), T))); ci = r["ci"][i][0].tolist(); Q = dict(zip(ci, soft(r["cs"][i][0].astype(float), T))); best = ci[int(np.argmax(r["cs"][i][0]))]
                w = list(set(P) | set(Q)); pv = np.array([P.get(x, 0) for x in w]); qv = np.array([Q.get(x, 0) for x in w]); g = -np.log(-np.log(rng.random((40, len(w))))); same = np.mean(np.argmax(np.log(pv + 1e-30) + g, 1) == np.argmax(np.log(qv + 1e-30) + g, 1)); A.append((P.get(best, 0), np.minimum(pv, qv).sum(), same))
        print(f"temperature {T}: first guess accepted: best word {np.mean([x[0] for x in A]):.3f}, sampled with rejection {np.mean([x[1] for x in A]):.3f}, same noise {np.mean([x[2] for x in A]):.3f}")
