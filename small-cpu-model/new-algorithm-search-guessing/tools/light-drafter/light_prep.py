"""Converts the drafter to the layout of light.h: light_prep.py DRAFT.safetensors INPUTS COMMON.bin OUT [LEVELS] [DAMP]

W[i][j] = row[i] * level[code] * col[j], plus a shift per row. INPUTS: folder with real inputs of every matrix (FP16), 0 fc, 1 the fed
states, then per layer 2 q and kv, 3 out, 4 gate and up, 5 down. The weights are rounded one column after another, and the
columns still to come make up for the error (GPTQ) on these inputs."""
import json, struct, sys, time
import numpy as np
from scipy.linalg import cholesky, lapack

D, QD, H = 2048, 4096, 8192
src, inputs, common, out = sys.argv[1:5]; LEVELS = int(sys.argv[5]) if len(sys.argv) > 5 else 16; DAMP = float(sys.argv[6]) if len(sys.argv) > 6 else .5
with open(src, 'rb') as f: n = struct.unpack('<Q', f.read(8))[0]; head = json.loads(f.read(n))
raw = np.memmap(src, np.uint8, 'r', 8 + n)

def tensor(name):
    s, e = head[name]['data_offsets']
    return (np.frombuffer(raw[s:e], np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(head[name]['shape'])

def lloyd(x, w, k):   # k levels for values x with weights w
    c = np.quantile(x, (np.arange(k) + .5) / k) * 1.3
    for _ in range(60):
        i = np.searchsorted((c[1:] + c[:-1]) / 2, x); c = np.sort(np.bincount(i, x * w, k) / np.maximum(np.bincount(i, w, k), 1e-9))
    return c

def gram(parts, C):   # mean and spread of the inputs, every source counts the same
    mu = 0; G = np.zeros((C, C), np.float32)
    for k in parts:
        X = np.fromfile(f'{inputs}/{k}.f16', np.float16).reshape(-1, C); m = np.zeros(C); g = np.zeros((C, C), np.float32)
        for a in range(0, len(X), 4096): x = X[a:a + 4096].astype(np.float32); m += x.sum(0); g += x.T @ x
        mu = mu + m / len(X) / len(parts); G += g / len(X) / len(parts)
    size = np.sqrt(np.diag(G)); return mu.astype(np.float32), size, G - np.outer(mu, mu).astype(np.float32)

def convert(names, mu, size, G, size_col):
    W0 = np.concatenate([tensor(x) for x in names]); R, C = W0.shape
    sz = np.maximum(size_col, size_col.mean() * 1e-3); col = np.sqrt(np.sqrt((W0 * W0).mean(0) + 1e-20) / sz); col /= np.exp(np.log(col).mean()); col = col.astype(np.float32); W = W0 / col
    S = G * col[:, None] * col; imp = np.maximum(np.diag(S), 0) + 1e-3 * np.diag(S).mean(); imp = imp / imp.mean()
    rms = np.sqrt((W * W * imp).mean(1)); rng = np.random.default_rng(0); r, c = rng.integers(0, R, 400000), rng.integers(0, C, 400000)
    lev = lloyd(W[r, c] / rms[r], imp[c], LEVELS); q = np.rint(lev * 127 / np.abs(lev).max()).astype(np.int8); unit = np.abs(lev).max() / 127; lv = q.astype(np.float32)
    q = np.r_[q, np.zeros(16 - LEVELS, np.int8)]; grid = np.searchsorted((lv[1:] + lv[:-1]) / 2, np.arange(-400, 401) / 2).astype(np.uint8)   # code of the nearest level
    near = lambda x: grid[np.clip(np.rint(x * 2), -400, 400).astype(np.int32) + 400]; row = np.empty(R, np.float32)
    for a in range(0, R, 512):
        w = W[a:a + 512]; best = None
        for f in (.82, .9, .97, 1.04, 1.12, 1.22):
            s = rms[a:a + 512] * unit * f; e = ((w - s[:, None] * lv[near(w / s[:, None])]) ** 2 * imp).sum(1)
            if best is None: best = [e, s]
            else: b = e < best[0]; best = [np.where(b, e, best[0]), np.where(b, s, best[1])]
        row[a:a + 512] = best[1]
    order = np.argsort(-np.diag(S)); A = S[np.ix_(order, order)].copy(); A[np.diag_indices(C)] += DAMP * np.diag(A).mean()
    L = cholesky(A, lower=True, overwrite_a=True, check_finite=False); inv, _ = lapack.spotri(L, lower=1, overwrite_c=True); inv = np.tril(inv); inv += np.tril(inv, -1).T; U = cholesky(inv, lower=False, overwrite_a=True, check_finite=False); del inv, L
    X = np.asfortranarray(W[:, order] / row[:, None]); K = np.empty((R, C), np.uint8, 'F'); B = 128
    for a in range(0, C, B):
        b = min(a + B, C); E = np.empty((R, b - a), np.float32, 'F')
        for j in range(a, b):
            k = near(X[:, j]); K[:, j] = k; e = (X[:, j] - lv[k]) / U[j, j]; E[:, j - a] = e
            if j + 1 < b: X[:, j + 1:b] -= np.outer(e, U[j, j + 1:b])
        if b < C: X[:, b:] -= E @ U[a:b, b:]
    code = np.empty((R, C), np.uint8); code[:, order] = K; V = lv[code]; SV = V @ S; row = (W * SV).sum(1) / (V * SV).sum(1); err = W - row[:, None] * V
    lost = ((err @ S) * err).sum() / ((W @ S) * W).sum(); shift = (err * col) @ mu
    c = code.reshape(R // 64, 4, 16, C // 64, 16, 4).transpose(0, 3, 1, 4, 2, 5).reshape(-1, 8, 2, 64); packed = c[:, :, 0] | c[:, :, 1] << 4
    return lost, struct.pack('<2i', R, C) + q.tobytes() + row.astype(np.float32).tobytes() + col.tobytes() + shift.astype(np.float32).tobytes() + packed.tobytes()

with open(out, 'wb') as o:
    o.write(b'LIGHT-2\0'); t0 = time.time()
    def do(names, g, size=None): lost, data = convert(names, *g, g[1] if size is None else size); print(f'{names[0]}: {lost:.4f}  {time.time() - t0:.0f} s', flush=True); o.write(data)
    do(['fc.weight'], gram([0], 5 * D))
    for l in range(5):
        p = f'layers.{l}.'; a = p + 'self_attn.'; both = gram([1, 2 + 4 * l], D)
        do([a + 'q_proj.weight'], gram([2 + 4 * l], D), both[1]); do([a + 'k_proj.weight', a + 'v_proj.weight'], both)
        do([a + 'o_proj.weight'], gram([3 + 4 * l], QD)); do([p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight'], gram([4 + 4 * l], D)); do([p + 'mlp.down_proj.weight'], gram([5 + 4 * l], H))
    c = np.fromfile(common, np.int32); o.write(struct.pack('<i', len(c)) + c.tobytes())
