import numpy as np, sys
exec(open('ctx.py').read()); ids,sc,first,tr,T,own=[d[k] for k in ('ids','sc','first','tr','T','own')]; tr=tr.astype(np.float32); n=len(A); ix=np.arange(n)
lse=lambda x: np.log(np.exp(x-x.max(-1,keepdims=True)).sum(-1))+x.max(-1)
B=np.zeros((n,7,48),np.float32)
for m in range(5,-1,-1): B[:,m]=lse(sc[:,m+1,None,:]+tr[:,m]+.2*B[:,m+1,None,:])-lse(sc[:,m+1])[:,None]
B-=B.mean(-1,keepdims=True)
order=np.lexsort((I,A)); K=1+1+8+2
def X(i,m,prev_k,c,hist):
    s=sc[i,m]+(first[i] if m==0 else tr[i,m-1,prev_k]); o,sh=feats(c,hist,ids[i,m]); x=np.zeros((48,K),np.float32); x[:,0]=s-s.max(); x[:,1]=B[i,m]
    for q in range(1,9): x[:,1+q]=o==q
    x[:,10]=sh*(o>0)*(o<=3); x[:,11]=sh*(o>3); return x
S=[];Y=[];C=[];M_=[]; cur=None
for i in order:
    if A[i]!=cur: cur=A[i]; c=Ctx(tok[int(cur)])
    c.to(int(I[i])); hist=c.t[max(0,I[i]-8):I[i]+1]; pk=None
    for m in range(7):
        w=np.flatnonzero(ids[i,m]==T[i,m])
        if not len(w): break
        S.append(X(i,m,pk,c,hist)); Y.append(w[0]); C.append(cur); M_.append(m); pk=w[0]; hist=hist+[int(T[i,m])]
S=np.array(S); Y=np.array(Y); C=np.array(C); print('samples',S.shape)
def fit(S,Y,use):
    S=S[:,:,use]; b=np.zeros(len(use)); b[0]=1
    for _ in range(15):
        z=S@b; z-=z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True); mu=np.einsum('sk,skf->sf',p,S); g=(S[np.arange(len(Y)),Y]-mu).sum(0)-.5*b*(np.arange(len(use))>0); H=np.einsum('sk,skf,skg->fg',p,S,S,optimize=True)-mu.T@mu+.5*np.eye(len(use)); b+=np.linalg.solve(H,g)
    return b
def walk(par,use):
    out=np.zeros((n,7),int); pr=np.zeros((n,7)); cur=None
    for i in order:
        if A[i]!=cur: cur=A[i]; c=Ctx(tok[int(cur)]); b=par[cur]
        c.to(int(I[i])); hist=c.t[max(0,I[i]-8):I[i]+1]; k=None
        for m in range(7): z=X(i,m,k,c,hist)[:,use]@b; k=int(z.argmax()); out[i,m]=ids[i,m,k]; p=np.exp(z-z.max()); pr[i,m]=1/p.sum(); hist=hist+[int(out[i,m])]
    return out,pr
if __name__=='__main__':
    base=np.cumprod(d['g']==T,1).sum(1); U=np.unique(A); print('engine: first %.4f in a row %.4f'%((base>0).mean(),base.mean()))
    for name,use in (('backward',[0,1]),('context',[0]+list(range(2,12))),('both',list(range(12)))):
        par={z:fit(S[C!=z],Y[C!=z],use) if len(U)>1 else fit(S,Y,use) for z in U}; o,p=walk(par,use); h=np.cumprod(o==T,1).sum(1); g=np.array([h[A==z].mean()/base[A==z].mean()-1 for z in U])
        print(name,'first %.4f in a row %.4f gain'%((h>0).mean(),h.mean()),(100*g).round(1),'mean %.2f +- %.2f %%'%(100*g.mean(),100*g.std(ddof=1)/len(g)**.5 if len(g)>1 else 0),par[U[0]].round(2)); np.savez(f'fuse_{name}.npz',o=o,p=p)
