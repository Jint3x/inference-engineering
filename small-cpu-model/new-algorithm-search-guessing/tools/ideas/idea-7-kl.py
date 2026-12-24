import numpy as np, json, struct, glob, sys
def tensor(name):
    for q in sorted(glob.glob('../hf/*.safetensors')):
        with open(q,'rb') as h:
            k=struct.unpack('<Q',h.read(8))[0]; j=json.loads(h.read(k))
            if name in j: s,e=j[name]['data_offsets']; h.seek(8+k+s); return (np.frombuffer(h.read(e-s),np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(j[name]['shape'])
W=tensor('lm_head.weight').T; name,seq,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=2048
ref=np.memmap(f'../data/{name}.hidden',np.float32,'r').reshape(-1,D)[:n]; names=sys.argv[4:]; H=[np.fromfile(f'../q/{x}',np.float16).reshape(-1,D)[:n] for x in names]
import os
m=np.fromfile(f'../data/{name}.mask',np.int32)[1:n+1]>0 if os.environ.get('MASK') else np.ones(n,bool)
at=np.where(m)[0]; at=at[::max(1,len(at)//int(os.environ.get("N",1500)))]
def ls(h): z=h.astype(np.float32)@W; z-=z.max(1,keepdims=True); return z-np.log(np.exp(z).sum(1,keepdims=True))
kl=[[] for _ in names]; kb=[[] for _ in names]
for s in range(0,len(at),100):
    a=at[s:s+100]; p=ls(ref[a]); P=np.exp(p); q=[ls(h[a]) for h in H]
    for i,x in enumerate(q): kl[i].append((P*(p-x)).sum(1)); kb[i].append((np.exp(q[0])*(q[0]-x)).sum(1))
kl=[np.concatenate(k) for k in kl]; kb=[np.concatenate(k) for k in kb]
for i,x in enumerate(names): d=kl[i]-kl[0]; print(f'{x}: KL to the original {kl[i].mean():.5f}, difference to the first {d.mean():+.5f} +- {d.std()/len(d)**.5:.5f}, KL from the first {kb[i].mean():.5f}, places {len(d)}')
