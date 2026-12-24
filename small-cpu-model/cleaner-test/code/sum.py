"""The table of the long conversations: only words that the model wrote. Errors: see read.py. Usage: sum.py FOLDER"""
import os, sys
import numpy as np
folder = sys.argv[1]; NAMES = 'e,4,6,4<6:16:8,4<6:64:64,4<6:turn,3<6:16:8'
sys.argv = [sys.argv[0], NAMES]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read

def load(name):
    if os.path.exists(f'{folder}/w-{name}.f32'): at, kl, same, _ = read.load(f'{folder}/w-{name}.f32'); return at, kl, same
    # the first run of conversation 1 compared every second word, also words of the user, had a 3-bit version and no "turn"
    a = np.fromfile(f'{folder}/{name}.f32', np.float32).reshape(-1, 22); m = np.fromfile(f'{folder}/{name}.mask', np.int32); at = a[:, 0].astype(int); a = a[(m[at] > 0) & (m[at + 1] > 0)]
    order = [0, 1, 2, 3, 4, None, 6]; pick = lambda s: np.stack([a[:, 1 + s + 3 * i] if i is not None else np.full(len(a), np.nan) for i in order], 1)
    return a[:, 0].astype(int), pick(0), pick(1)

def show(label, k, same):
    print(f'{label:42}{len(k):6} ' + ' '.join(f'{x:8.4f}' for x in k.mean(0)[1:]) + '  | ' + ' '.join('%.2f+-%.2f' % read.ratio(k, i, 1) for i in range(2, 7)) + '  | ' + ' '.join(f'{100 * x:.1f}' for x in same.mean(0)[1:]))

print('KL against the original model for ' + ', '.join(NAMES.split(',')[1:]) + ' | the same divided by plain 4 bits, from 6 on | same first word in %, all in this order')
parts = {'all words of the model': [], 'words 10,240 to 12,288': [], 'the same, history cut at 8,192': []}
for k in (1, 3, 4):
    at, kl, same = load(f'talk{k}'); a2, k2, s2 = load(f'tail{k}'); a2 = a2 + 8192; both = np.intersect1d(at[at >= 10240], a2); i, j = np.isin(at, both), np.isin(a2, both); print(f'conversation {k}')
    for (label, rows), x in zip(parts.items(), ((kl, same), (kl[i], same[i]), (k2[j], s2[j]))): show('  ' + label, *x); rows.append(x)
print('mean of the three conversations, each with the same weight')
for label, rows in parts.items():
    m = np.array([[r[0][:, q].mean() / r[0][:, 1].mean() for q in range(1, 7)] for r in rows]); print(f'  {label:40}{"":6} ' + ' '.join(f'{x:8.4f}' for x in np.mean([r[0].mean(0)[1:] for r in rows], 0)) + '  | ' + ' '.join(f'{x:.2f}      ' for x in m.mean(0)[1:]))
