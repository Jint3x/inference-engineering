"""Fits the chance that a drafted token is right: fit_confidence.py RECORDED [REPLAY]. A recorded line is D place last (token own share)*7.
own: the drafter's own confidence. share: the token's probability among the drafter's words. The fit is logistic on both logits."""
import sys, numpy as np
D, T = 15.8, lambda k, depth: 52 + 2.7 * depth / 1000 + (k - 1) * (16 + .35 * depth / 1000)      # ms per draft, ms for k tokens at once
def load(path):
    talks, end = [], None
    for line in open(path):
        w = line.split(); at = int(w[1])
        if at != end: talks.append([])
        end = at + 1; talks[-1].append((at, int(w[2]), [int(x) for x in w[3::3]], np.array(w[4::3], float), np.array(w[5::3], float)))
    return [t for t in talks if len(t) > 20]
logit = lambda p: (lambda q: np.log(q / (1 - q)))(np.clip(p, 1e-4, 1 - 1e-4))
def samples(talks):
    """features and hits of every drafted token whose predecessors in the draft were right"""
    X, y, who = [], [], []
    for n, t in enumerate(talks):
        out = [r[1] for r in t]
        for i, (_, _, tok, own, share) in enumerate(t):
            for j in range(7):
                if i + 1 + j >= len(out): break
                hit = out[i + 1 + j] == tok[j]; X.append((1, logit(own[j]), logit(share[j]))); y.append(hit); who.append(n)
                if not hit: break
    return np.array(X), np.array(y, float), np.array(who)
def fit(X, y, use):
    w = np.zeros(3)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X[:, use] @ w[use])); H = (X[:, use] * (p * (1 - p))[:, None]).T @ X[:, use] + 1e-6 * np.eye(len(use)); w[use] += np.linalg.solve(H, X[:, use].T @ (y - p))
    return w
def loss(X, y, w): p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
def replay(t, w, least):
    out = [r[1] for r in t]; i = ms = sent = hits_all = 0
    while i < len(t) - 9:
        depth, _, tok, own, share = t[i]; p = np.cumprod(1 / (1 + np.exp(-(w[0] + w[1] * logit(own) + w[2] * logit(share))))); k = int((p >= least).sum()) if least is not None else 0
        hits = 0
        while hits < k and out[i + 1 + hits] == tok[hits]: hits += 1
        ms += T(1 + k, depth) + (D if least is not None else 0); i += hits + 1; sent += k; hits_all += hits
    return ms / i, sent, hits_all, i
if __name__ == "__main__":
    train = load(sys.argv[1]); X, y, who = samples(train); own = np.array([0, 1., 0]); print(len(train), "answers,", len(y), "drafted tokens reached,", f"{y.mean():.2f} right")
    fits = {"own as it is": own, "own, fitted": fit(X, y, [0, 1]), "share, fitted": fit(X, y, [0, 2]), "both, fitted": fit(X, y, [0, 1, 2])}
    test = load(sys.argv[2]) if len(sys.argv) > 2 else train; Z = samples(test)
    for name, w in fits.items():
        print(name.ljust(14), np.round(w, 3), f"log loss {loss(X, y, w):.4f}, on the other record {loss(*Z[:2], w):.4f}")
        for least in (.3, .35, .4, .45, .5, .55):
            r = [replay(t, w, least) for t in train]; q = [replay(t, w, least) for t in test]
            print(f"    from {least}: {np.mean([a[0] for a in r]):.2f} ms per token | " + " ".join(f"{1000 / a[0]:.1f}" for a in q) + f" | mean {1000 / np.mean([a[0] for a in q]):.2f} tokens/s, {sum(a[2] for a in q)} of {sum(a[1] for a in q)} right")
