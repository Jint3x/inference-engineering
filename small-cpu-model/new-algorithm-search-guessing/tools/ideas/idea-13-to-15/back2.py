import numpy as np
d=np.load('back.npz'); ids,sc,first,tr,T,A,g=[d[k] for k in ('ids','sc','first','tr','T','A','g')]; tr=tr.astype(np.float32); n=len(A)
lse=lambda x: np.log(np.exp(x-x.max(-1,keepdims=True)).sum(-1))+x.max(-1)
def back(lam,depth):   # B[m][a]: what the places after m say about word a at place m
    B=np.zeros((n,7,48),np.float32)
    for m in range(5,-1,-1): B[:,m]=lse(sc[:,m+1,None,:]+tr[:,m]+(lam*B[:,m+1,None,:] if depth>1 else 0))-lse(sc[:,m+1])[:,None]
    return B
def walk(lam,depth=1):
    B=back(lam,depth); out=np.zeros((n,7),int); k=None; ix=np.arange(n)
    for m in range(7): s=sc[:,m]+(first if m==0 else tr[ix,m-1,k])+lam*B[:,m]; k=s.argmax(1); out[:,m]=ids[ix,m,k]
    ok=np.cumprod(out==T,1); return out,ok
o,ok=walk(0); print('same as the engine',(o==g).mean().round(4)); base=ok.sum(1)
for dep in (1,6):
    for lam in (-.3,-.1,0,.05,.1,.2,.3,.5,1): o,k=walk(lam,dep); h=k.sum(1); dd=np.array([h[A==z].mean()/base[A==z].mean()-1 for z in np.unique(A)]); print(dep,lam,'first %.4f, in a row %.4f, by conversation %+.2f +- %.2f %%'%(k[:,0].mean(),h.mean(),100*dd.mean(),100*dd.std(ddof=1)/len(dd)**.5))
