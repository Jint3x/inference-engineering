# do experts repeat each other? largest similarity of a row to any other row of the layer (and to the shared expert, other layers)
import sys
from an import *
import time
t0=time.time(); rng=np.random.default_rng(0)
def rows(l,p,es): return np.concatenate([np.array(exp(l,e,p),dtype=np.float32) for e in es])
def unit(a): return a/np.linalg.norm(a,axis=1,keepdims=True)
for l in (3,14,25):
    G=unit(rows(l,'gate_proj',range(160))); U=unit(rows(l,'up_proj',range(160))); pick=rng.choice(len(G),512,replace=False)
    dn=np.concatenate([np.array(exp(l,e,'down_proj'),dtype=np.float32).T for e in range(160)]); Dn=unit(dn)
    for n,A,B in (('gate-gate',G,G),('up-up',U,U),('gate-up',G,U),('down-down',Dn,Dn),('up-down',U,Dn)):
        c=np.abs(A[pick]@B.T); 
        if A is B: c[np.arange(512),pick]=0
        m=c.max(1); same=np.array([c[i,(q//512)*512:(q//512+1)*512].max() for i,q in enumerate(pick)])
        # what the best 1 and best 4 other rows explain of a row
        o=np.argsort(-c,1)[:,:16]; ex=[]
        for k in (4,16): ex.append(np.mean([np.sum((np.linalg.qr(B[o[i,:k]].T)[0].T@A[pick[i]])**2) for i in range(128)]))
        print(l,n,'largest similarity: median %.2f, 90%% %.2f, max %.2f; same expert %.2f; energy explained by best 1/4/16 rows %.3f %.3f %.3f'%(np.median(m),np.quantile(m,.9),m.max(),np.median(same),np.mean(m**2),*ex),flush=True)
print(round(time.time()-t0),'s; pure chance: about 0.10')
