"""Which rough copy of the output matrix is good enough? rough.py HIDDEN MODEL: errors of rough scores and the rank of the right words.
HIDDEN comes from hidden.cpp, the vectors that go into the output layer."""
import sys
import numpy as np
sys.path.insert(0, '../llama.cpp/gguf-py')
import gguf
tensors = {t.name: t for t in gguf.GGUFReader(sys.argv[2]).tensors}
W = gguf.quants.dequantize(tensors['output.weight'].data, tensors['output.weight'].tensor_type).astype(np.float32)
H = np.fromfile(sys.argv[1], np.float32).reshape(-1, 2048); norm = np.abs(np.array(tensors['output_norm.weight'].data, np.float32))
calib, test = H[:1024], H[1024:][::4]
m = W.mean(0); C = W - m; const = test @ m; ew = C.std(0); true = np.sqrt((calib**2).mean(0))
E = test @ W.T; order = np.argsort(-E, 1)[:, :20]
def quant(X, bits):
    L = 2**bits; s = X.std(1, keepdims=True) * {1: 1.6, 2: 1.0}[bits]
    q = np.clip(np.floor(X / s + L/2), 0, L-1) + 0.5 - L/2; s = (X*q).sum(1, keepdims=True) / (q*q).sum(1, keepdims=True); return q, s
def int8(A): a = np.abs(A).max(1, keepdims=True) / 127; return np.round(A / a), a
def report(name, bits, c, heavy):
    light = np.setdiff1d(np.arange(2048), heavy)
    q, s = quant(C[:, light] * c[light], bits); A, a = int8(test[:, light] / c[light]); R = (A @ q.T) * a * s.T + const[:, None]
    if len(heavy):
        V = C[:, heavy]; u = np.abs(V).max(0) / 127; Q = np.round(V / u); B, b = int8(test[:, heavy] * u); R += (B @ Q.T) * b
    err = R - E; ranks = np.array([(R[i][None] > R[i, order[i]][:, None]).sum(1) for i in range(len(test))])
    def kl(K):
        out = []
        for i in range(len(test)):
            z = R[i].copy(); top = np.argpartition(-z, K)[:K]; z[top] = E[i, top]
            p = E[i] - np.logaddexp.reduce(E[i].astype(np.float64)); l = z - np.logaddexp.reduce(z.astype(np.float64)); out.append((np.exp(p)*(p-l)).sum())
        return np.mean(out), np.max(out)
    print(f"{name:32s} err {err.std():.3f} | worst rank of top-1 {ranks[:,0].max()}, top-5 {ranks[:,:5].max()}, top-20 {ranks.max()} | KL 256: %.1e %.1e, 1024: %.1e %.1e" % (*kl(256), *kl(1024)), flush=True)
by_true, by_norm = np.argsort(-true*ew), np.argsort(-norm*ew); one = np.ones(2048, np.float32)
for bits in (2, 1):
    report(f'{bits} bit, 32 heavy', bits, one, by_true[:32])
    report(f'{bits} bit, 64 heavy', bits, one, by_true[:64])
    report(f'{bits} bit, 64 heavy, scaled', bits, np.sqrt(true/ew), by_true[:64])
    report(f'{bits} bit, 128 heavy, scaled', bits, np.sqrt(true/ew), by_true[:128])
report('2 bit, 64 heavy by norm', 2, one, by_norm[:64])
