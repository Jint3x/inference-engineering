# Rows stored in the eigenbasis of the layer's inputs, as a list of 64-byte lines sorted by use: how small is the error when reading stops after L lines?
import sys; sys.path.insert(0,'.')
from lib import *
l=int(sys.argv[1]); S=St(); Q=Mcq(['a4.mcq']); X=np.fromfile(f'cal.{l}.x',np.float32).reshape(-1,D); Xe=np.fromfile(f'ev.{l}.x',np.float32).reshape(-1,D); We=np.fromfile(f'ev.{l}.w',np.float32).reshape(-1,160)[:len(Xe)]
lam,V=np.linalg.eigh((X.T@X).astype(np.float64)/len(X)); lam=lam[::-1].copy(); V=V[:,::-1].astype(np.float32); print('energy in first 1,8,64,256,1024 directions',np.round(np.cumsum(lam)[[0,7,63,255,1023]]/lam.sum(),3))
es=[3,40,77,110]; P=f'model.layers.{l}.mlp.experts.'
W=np.concatenate([S(P+f'{e}.up_proj.weight') for e in es]); R=W@V; vw=(R**2).mean(0)
p=lam*vw; print('coding gain of the basis: %.2f bits (half log2 AM/GM)'%(0.5*np.log2(p.mean()/np.exp(np.log(p).mean()))))
NB=np.array([1,0.363,0.1175,0.0345,0.0095,0.0025,0.00066,0.00017,0.00005])
# greedy list of lines: a line gives one more bit to 512 neighbouring coefficients, or two bits to 256, 4 to 128, 8 to 64
order=np.argsort(-p); p=p[order]; b=np.zeros(D,int); hist=[]; blocks=[(a,min(D,a+n),512//n) for n in (64,128,256,512) for a in range(0,D,n)]
for L in range(80):
    best=max(blocks,key=lambda x:(p[x[0]:x[1]]*(NB[b[x[0]:x[1]]]-NB[np.minimum(8,b[x[0]:x[1]]+x[2])])).sum() if b[x[0]:x[1]].max()+x[2]<=8 else -1); b[best[0]:best[1]]+=best[2]; hist.append(((p*NB[b]).sum()/p.sum(),b.copy(),best))
print('calculated error / signal after 4,8,12,16,20,24,28,32 lines (32 lines = 4 bits):',[round(hist[i-1][0],4) for i in (4,8,12,16,20,24,28,32)])
C=[Xe[We[:,e]>0] for e in es]
for tag,L in (('8 lines, 1 bit',8),('12',12),('16, 2 bits',16),('20',20),('24, 3 bits',24),('32, 4 bits',32),('40',40)):
    bb=np.zeros(D,int); bb[order]=hist[L-1][1]; Rq=np.zeros_like(R); sc=R.std(0) if False else np.sqrt(vw)
    z=np.random.default_rng(0).standard_normal(400000)
    rs=R.std(1,keepdims=True)/np.sqrt((vw).mean()); T=R/(rs*sc)
    for k in range(1,9):
        c=np.where(bb==k)[0]
        if len(c)==0: continue
        # Lloyd levels for k bits
        q=np.quantile(z,(np.arange(2**k)+.5)/2**k)
        for _ in range(60):
            cut=(q[1:]+q[:-1])/2; idx=np.searchsorted(cut,z); n=np.bincount(idx,minlength=2**k); q=np.where(n>0,np.bincount(idx,z,2**k)/np.maximum(n,1),q)
        Rq[:,c]=q[np.searchsorted((q[1:]+q[:-1])/2,T[:,c])]
    Rq=(Rq*rs*sc).astype(np.float32); e=0;s=0;b4=0
    for i,x in enumerate(C): t=x@W[i*512:i*512+512].T; e+=((((x@V)@Rq[i*512:i*512+512].T)-t)**2).sum(); s+=(t**2).sum(); b4+=((x@Q(f'layer{l}.expert{es[i]}.in')[512:].T-t)**2).sum() if L==32 else 0
    print(f'{tag:16s} measured error / signal {e/s:.4f}', f'; our 4-bit file {b4/s:.4f}' if L==32 else '')
