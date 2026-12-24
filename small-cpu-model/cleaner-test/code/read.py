"""Paired reading of cleaner.cpp outputs. Usage: read.py LABELS FILE[:MASK][:FROM-TO].. ; errors come from 200 draws of whole blocks of 64 places."""
import sys
import numpy as np
names = sys.argv[1].split(','); rng = np.random.default_rng(0)
def load(path): a = np.fromfile(path, np.float32).reshape(-1, 1 + 3 * len(names)); return a[:, 0].astype(int), a[:, 1::3], a[:, 2::3], a[:, 3::3]
def ratio(k, i, j, size=64):
    b = [k[s:s + size] for s in range(0, len(k), size)]; s = np.array([x.sum(0) for x in b]); d = rng.integers(0, len(b), (200, len(b)))
    r = s[d][:, :, i].sum(1) / s[d][:, :, j].sum(1); return k[:, i].sum() / k[:, j].sum(), r.std()
if __name__ == '__main__':
    base = names.index('4'); print(f"{'':34}" + ''.join(f'{n:>14}' for n in names[1:]))
    for arg in sys.argv[2:]:
        p = arg.split(':'); at, kl, same, loss = load(p[0]); keep = np.ones(len(at), bool)
        for q in p[1:]:
            if '-' in q: a, b = map(int, q.split('-')); keep &= (at >= a) & (at < b)
            else: keep &= np.fromfile(q, np.int32)[at] > 0
        k = kl[keep]; print(f'{arg[-34:]:34}' + ''.join(f'{x:14.4f}' for x in k.mean(0)[1:]) + f'   {keep.sum()} places')
        print(f"{'  against plain 4 bits':34}" + ''.join('{:>14}'.format('%.2f+-%.2f' % ratio(k, i, base)) for i in range(1, len(names))))
        print(f"{'  same first word %':34}" + ''.join(f'{100 * x:14.1f}' for x in same[keep].mean(0)[1:]))
