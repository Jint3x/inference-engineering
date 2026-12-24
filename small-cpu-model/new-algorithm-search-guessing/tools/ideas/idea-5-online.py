import numpy as np, sys, json, struct, glob
K=48; M=3; D=2048; f=sys.argv[1]
dt=np.dtype([('i','i4'),('t','i4',M+1),('top','i4'),('g','i4',M),('su','f4',M),('ids','i4',(M,K)),('sc','f4',(M,K)),('tot','f4',(M,K)),('h','f2',(M+1,D))])
a=np.fromfile(f,dt,count=__import__('os').path.getsize(f)//dt.itemsize); n=len(a); print('places',n)
def tensor(name):
    for q in sorted(glob.glob('../hf/*.safetensors')):
        with open(q,'rb') as h:
            k=struct.unpack('<Q',h.read(8))[0]; j=json.loads(h.read(k))
            if name in j: s,e=j[name]['data_offsets']; h.seek(8+k+s); return (np.frombuffer(h.read(e-s),np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(j[name]['shape'])
W=tensor('lm_head.weight'); H=a['h'][:,0].astype(np.float32); B=a['h'][:,M].astype(np.float32); top=a['top']; ids=a['ids'][:,0]; mk=a['tot'][:,0]-a['sc'][:,0]
base=a['g'][:,0]==top; print('first guess right %.3f'%base.mean(),'right word among the 48 %.3f'%(ids==top[:,None]).any(1).mean(),'state distance %.2f of its size'%(((H-B)**2).sum()/(B**2).sum()))
WC=W[ids]  # n x 48 x D
def acc(C): s=np.einsum('nd,nkd->nk',H+C,WC)+mk; p=ids[np.arange(n),s.argmax(1)]; return p==top
print('rebuilt %.3f'%acc(np.zeros_like(H)).mean()); warm=n//4; step=250
E=B-H
for lam in (.3,1,3,10):
  for be in (.5,1.0):
    C=np.zeros_like(H)
    for s in range(step,n,step):
        x=H[:s]; m=x.mean(0); me=E[:s].mean(0); y=x-m; G=y@y.T; G[np.diag_indices(s)]+=lam*np.trace(G)/s; al=np.linalg.solve(G,E[:s]-me); C[s:s+step]=(((H[s:s+step]-m)@y.T)@al+me)*be
    r=acc(C)[warm:]; b=base[warm:]; print(f'lam {lam} part {be}: right {r.mean():.4f} against {b.mean():.4f}, fixed {(r&~b).sum()}, broken {(b&~r).sum()}, error left {((E[warm:]-C[warm:])**2).sum()/(E[warm:]**2).sum():.3f}',flush=True)
