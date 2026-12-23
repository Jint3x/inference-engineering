"""Chooses the bits of every matrix: the fewest bytes read per token for a given loss.

alloc.py ERRORS SENSITIVITY OUT_PLAN TARGET_KL [error ratios of 2, 4, 5 and 6 bits against 3 bits]
ERRORS: table= of the quantizer at 3 bits (matrix, bits, relative error, size of its output, bytes, and how often each expert is used)
SENSITIVITY: from sens (layers, part, KL when this part of these layers drops from 4 to 3 bits)
"""
import collections
import sys

import numpy as np

BITS = (3, 4, 5, 6)   # 2 bits were never tested in the running model


def group_losses(path, ratio):
    """KL of each part of each layer at 3 bits. Single groups are noisy, so each is averaged with (its layers' total x its part's total)."""
    kl = collections.defaultdict(dict)
    for a in map(str.split, open(path)):
        if a[0] != "base":
            kl[a[0]][a[1]] = float(a[2]) / (1 - ratio[4])
    full = {g: p for g, p in kl.items() if len(p) == 6}
    total = sum(sum(p.values()) for p in full.values())
    part_sum = collections.Counter()
    for p in full.values():
        part_sum.update(p)
    out = {}
    for g, p in kl.items():
        first, last = map(int, g.split("-"))
        for part, k in p.items():
            if g in full:
                k = max(0.5 * k + 0.5 * sum(p.values()) * part_sum[part] / total, 1e-5)
            else:   # layer 0 alone: too small to measure, take the mean layer
                k = max(k, part_sum[part] / 27)
            for l in range(first, last + 1):
                out[l, part] = k / (last + 1 - first)
    return out


def main():
    errors, sensitivity, out, target = sys.argv[1:5]
    ratio = dict(zip((2, 4, 5, 6), map(float, sys.argv[5:9]))) if len(sys.argv) > 8 else {2: 4.2, 4: 0.236, 5: 0.075, 6: 0.021}
    ratio[3] = 1.0
    err, ref, size, use = {}, {}, {}, collections.Counter()
    for line in open(errors):
        a = line.split()
        if a[0] == "use":
            use[a[1]] = int(a[2])
        else:
            err[a[0]], ref[a[0]], size[a[0]] = float(a[2]), float(a[3]), int(a[4])
    swap = group_losses(sensitivity, ratio)
    tokens = sum(use.values()) / 27 / 16
    items = []   # name(s), KL at 3 bits, weights read per token
    for (l, part), kl in swap.items():
        p = f"layer{l}."
        if part.startswith("expert"):
            e = [f"{p}expert{k}" for k in range(160)]
            n = np.array([use[x] for x in e], float)
            energy = np.array([ref[x + ".down"] if use[x] else 0 for x in e])
            energy += 20 * energy.sum() / n.sum()   # rarely used experts lean on the mean
            share = energy * np.array([err[x + part[6:]] for x in e])
            share /= share.sum()
            items += [([x + part[6:]], kl * s, size[x + part[6:]] / 3.25 * 8 * (m + 2) / tokens) for x, s, m in zip(e, share, n)]
        else:
            names = {"shared": [p + "shared.in", p + "shared.down"] if l else [p + "dense.in", p + "dense.down"]}.get(part, [p + part])
            items.append((names, kl, sum(size[x] for x in names) / 3.25 * 8))
    kl = np.array([i[1] for i in items])
    weights = np.array([i[2] for i in items])
    loss = np.stack([kl * ratio[b] for b in BITS], 1)
    size_ = np.stack([weights * (b + 0.25) / 8 for b in BITS], 1)

    def choose(price):
        c = np.argmin(loss + price * size_, 1)
        r = np.arange(len(c))
        return c, loss[r, c].sum(), size_[r, c].sum()

    for b, i in zip(BITS, range(len(BITS))):
        print(f"all {b} bits: KL {loss[:, i].sum():.4f}, {size_[:, i].sum() / 1e9:.3f} GB per token")
    for t in (0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, float(target)):
        lo, hi = 1e-16, 1e-6
        for _ in range(80):
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if choose(mid)[1] < t else (lo, mid)
        c, k, s = choose(lo)
        print(f"KL {k:.4f}: {s / 1e9:.3f} GB per token, mean {np.sum(weights * np.array(BITS)[c]) / weights.sum():.2f} bits")
    parts = collections.defaultdict(lambda: [0, 0])
    per_layer = collections.defaultdict(dict)
    for (names, _, w), i in zip(items, c):
        n = names[0].split(".")
        part = "expert." + n[2] if n[1].startswith("expert") else ".".join(n[1:])
        parts[part][0] += w * BITS[i]
        parts[part][1] += w
        a = per_layer[int(n[0][5:])].setdefault(part, [0, 0])
        a[0] += w * BITS[i]
        a[1] += w
    print("mean bits:", {p: round(a / b, 2) for p, (a, b) in parts.items()})
    for l in sorted(per_layer):
        print(l, {p: round(a / b, 1) for p, (a, b) in per_layer[l].items()})
    with open(out, "w") as f:
        for (names, _, _), i in zip(items, c):
            for n in names:
                print(n, BITS[i], file=f)


main()
