import numpy as np, sys, json, struct, mmap, os
HF='hf/'
idx=json.load(open(HF+'index.json'))['weight_map']
_c={}
def tensor(n):
    f=idx[n]
    if f not in _c:
        fh=open(HF+f,'rb'); k=struct.unpack('<Q',fh.read(8))[0]; h=json.loads(fh.read(k)); _c[f]=(np.memmap(HF+f,np.uint8,'r'),h,8+k)
    m,h,o=_c[f]; a,b=h[n]['data_offsets']; r=np.frombuffer(m[o+a:o+b],np.uint16).astype(np.uint32)<<16
    return r.view(np.float32).reshape(h[n]['shape'])
def exp(l,e,p): return tensor(f'model.layers.{l}.mlp.experts.{e}.{p}.weight')
def load(d,l):
    x=np.fromfile(f'{d}/x{l}',np.float32).reshape(-1,2048); r=np.fromfile(f'{d}/r{l}',np.float32).reshape(-1,160); h=np.memmap(f'{d}/h{l}',np.float32,'r').reshape(-1,512)
    n=len(x); cnt=(r>0).sum(0); start=n+np.concatenate([[0],np.cumsum(cnt)])
    return x,r,h,start
def hidden(r,h,start,e): return np.flatnonzero(r[:,e]>0), np.asarray(h[start[e]:start[e+1]])
