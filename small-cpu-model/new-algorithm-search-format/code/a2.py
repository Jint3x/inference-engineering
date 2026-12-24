# rows of gate and up: how accurately must each be read, given what it does to the answer? base bits are read for all rows (needed to find out)
import sys
from an import *
K=np.array([1,.363,.1188,.0374,.0115,.0035,.00104]); gain=K[:-1]-K[1:]
def fill(c,base,target,cap=6):
    v=(c[:,None]*gain[:cap]); v[:,:base]=np.inf; v=v.ravel(); o=np.argsort(-v); g=np.where(np.isinf(v[o]),(c[o//cap]*gain[o%cap]),v[o]); left=c.sum()-np.cumsum(g); m=max(np.searchsorted(-left,-target)+1,base*len(c)); return np.bincount(o[:m]//cap,minlength=len(c))
rng=np.random.default_rng(0)
for l in (5,14,22):
    x,r,h,st=load('lab/agent',l); n=len(x); pos=np.cumsum(r>0,0)-1
    toks=np.sort(rng.choice(np.arange(600,n-4),12,replace=False))
    W={}
    def w(e):
        if e not in W:
            g,u,d=(np.array(exp(l,e,p)) for p in('gate_proj','up_proj','down_proj')); W[e]=(g,u,(d**2).sum(0),(g**2).mean(1),(u**2).mean(1),d)
        return W[e]
    for T in (1,2,4):
        A=[]
        for t in toks:
            S={}
            for q in range(t,t+T):
                x2=(x[q]**2).sum()
                for e in np.flatnonzero(r[q]>0):
                    g,u,dn,gn,un,_=w(e); a=g@x[q]; b=u@x[q]; s=1/(1+np.exp(-a)); f=r[q,e]**2*dn*x2
                    c=np.concatenate([f*(b*(s+a*s*(1-s)))**2*gn, f*(a*s)**2*un]); dcol=r[q,e]**2*dn*(a*s*b)**2
                    if e in S: S[e][0]+=c; S[e][1]+=dcol
                    else: S[e]=[c,dcol.copy()]
            c=np.concatenate([v[0] for v in S.values()]); d=np.concatenate([v[1] for v in S.values()])
            row=[]
            for base in (0,1,2): row.append(fill(c,base,K[4]*c.sum()).mean())
            # everything together, one price: rows of gate/up (2048 wide) and columns of down (2048 tall) cost the same number of lines
            both=np.concatenate([c,d]); tgt=K[4]*both.sum(); 
            b=fill(both,0,tgt); row+= [b.mean()]
            v=both.copy(); bb=np.zeros(len(both),int); bb[:len(c)]=fill(both,1,tgt)[:len(c)]
            row+=[c.sum()/d.sum()]
            A.append(row)
        A=np.mean(A,0).round(2); print(l,T,'words: rows of gate/up with 0/1/2 base bits:',A[:3],'all three matrices, free choice:',A[3],'; error of rows / columns at equal bits',A[4],flush=True)
