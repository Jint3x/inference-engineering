import numpy as np, sys, json, struct, glob, os
raw=np.fromfile('rq.dat',np.int32); A=[]; o=0; D=2048
while o<len(raw):
    q,np_,n=raw[o:o+3]; o+=3; t=raw[o:o+n]; o+=n; r=raw[o:o+n*21].reshape(n,21); o+=n*21; A.append((len(A),np_,t,r[:,:7],r[:,7:14].copy().view(np.float32).astype(float),r[:,14:21].copy().view(np.float32).astype(float)))
HH=np.fromfile('rq.dat.h',np.float16).reshape(-1,5,D).astype(np.float32); at=np.cumsum([0]+[len(a[2]) for a in A]); print('answers',len(A),'words',at[-1],HH.shape); DR=.28
s=open('pol.py').read(); i=s.index("lit=lambda"); j=s.index("Xs=[X(a)"); exec(s[i:s.index("Rs=[good")].replace("float(sys.argv[1]) if len(sys.argv)>1 else .28",".28")); Rs=[good(a) for a in A]; Xs=[X(a)[:,:,:3] for a in A]
exec(s[s.index("def best("):s.index("def run(")])
rng=np.random.default_rng(0); fold=rng.permutation(len(A))%5
def al_(u): al=np.c_[np.ones(len(Rs[u]),bool),Rs[u][:,:-1]]; al[-8:]=False; return al
def auc(s,y): r=np.argsort(np.argsort(s)); p=y.sum(); q=len(y)-p; return (r[y].sum()-p*(p-1)/2)/(p*q)
CC=[None]*len(A)
for f in range(5):
    w=fit(np.concatenate([Xs[u][al_(u)] for u in range(len(A)) if fold[u]!=f]),np.concatenate([Rs[u][al_(u)] for u in range(len(A)) if fold[u]!=f]).astype(float))
    for z in np.where(fold==f)[0]: CC[z]=1/(1+np.exp(-Xs[z]@w))
def value(C,dr=DR): return [np.array([(lambda k:(min(k,int(Rs[z][i].sum()))+1)/(c[k+1]+dr))(best(C[z][i],dr)[0]) for i in range(len(A[z][2])-9)]) for z in range(len(A))]
V=value(CC); own=[a[4] for a in A]; VO=value(own)
def sim(V,C,go,dr=DR):
    W=T=0
    for z in range(len(A)):
        i=0; n=len(A[z][2])-9
        while i<n:
            if go(z,i): k=best(C[z][i],dr)[0]; got=min(k,int(Rs[z][i].sum()))+1; W+=got; T+=c[k+1]+dr; i+=got
            else: W+=1;T+=1;i+=1
    return W/T
print('own confidence %.3f, patch 4 formula refitted %.3f, perfect foresight %.3f'%(sim(VO,own,lambda *a:True),sim(V,CC,lambda *a:True),sim(V,CC,lambda z,i:V[z][i]>=1)))
w4=lambda a:1/(1+np.exp(.777-.174*lit(a[4])-.519*lit(a[5]))); C4=[w4(a) for a in A]; print('patch 4 as handed over %.3f'%sim(None,C4,lambda *a:True))
nz=lambda x:x/np.sqrt((x*x).sum(1,keepdims=True)); ok=np.concatenate([np.arange(len(a[2]))<len(a[2])-9 for a in A]); F=np.repeat(fold,[len(a[2]) for a in A]); y=np.concatenate([np.r_[v,np.zeros(9)] for v in V]); r1=np.concatenate([R[:,0] for R in Rs])
def ridge(X,y,lam,test_all=True):
    out=np.zeros(len(X))
    for f in range(5):
        tr=np.where(ok&(F!=f))[0]; te=np.where(F==f)[0]; m=X[tr].mean(0); a=X[tr]-m; G=a.T@a; G[np.diag_indices(len(G))]+=lam*np.trace(G)/len(G); out[te]=(X[te]-m)@np.linalg.solve(G,a.T@(y[tr]-y[tr].mean()))+y[tr].mean()
    return out

def tensor(name):
    for q in sorted(glob.glob('../hf/*.safetensors')):
        with open(q,'rb') as h:
            k=struct.unpack('<Q',h.read(8))[0]; j=json.loads(h.read(k))
            if name in j: s,e=j[name]['data_offsets']; h.seek(8+k+s); return (np.frombuffer(h.read(e-s),np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(j[name]['shape'])
t=np.concatenate([a[2] for a in A]); Em=tensor('model.embed_tokens.weight')[t]; Wt=tensor('lm_head.weight')[t]; liked=(Wt*HH[:,0]).sum(1); liked=(liked-liked.mean())/liked.std()
P=nz(HH[:,0]); E_=nz(Em-Em.mean(0))
for nm,X,lams in (('state',P,(.1,.3,1)),('state+word',np.c_[P,E_*.5],(.3,1,3)),('state+word+liked',np.c_[P,E_*.5,liked[:,None]*.3],(1,3))):
    for lam in lams:
        q=ridge(X,y,lam); g=[q[at[z]:at[z+1]] for z in range(len(A))]
        print(f'{nm}, lam {lam}: AUC pays off %.3f |'%auc(q[ok],(y>=1)[ok]),' '.join('%.2f:%.3f'%(th,sim(V,CC,lambda z,i:g[z][i]>=th)) for th in (1.,1.1,1.15,1.2,1.3)),flush=True)
