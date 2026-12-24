import numpy as np, sys
raw=np.fromfile('rp.dat',np.int32); A=[]; o=0
while o<len(raw):
    q,np_,n=raw[o:o+3]; o+=3; t=raw[o:o+n]; o+=n; r=raw[o:o+n*21].reshape(n,21); o+=n*21; A.append((len(A),np_,t,r[:,:7],r[:,7:14].copy().view(np.float32).astype(float),r[:,14:21].copy().view(np.float32).astype(float)))
lit=lambda x:np.log(x.clip(1e-4,.9999)/(1-x.clip(1e-4,.9999))); c=np.array([0,1,1.46,1.78,2.12,2.47,2.78,3.08,3.28]); DR=float(sys.argv[1]) if len(sys.argv)>1 else .28
def good(a):
    _,_,t,g,_,_=a; n=len(t); R=np.zeros((n,7),bool); ok=np.ones(n,bool)
    for k in range(7): m=np.zeros(n,bool); i=np.arange(max(0,n-1-k)); m[i]=g[i,k]==t[i+1+k]; ok=ok&m; R[:,k]=ok
    return R
def X(a):
    s,p=lit(a[4]),lit(a[5]); d=np.broadcast_to(np.arange(7),s.shape); cum=np.cumsum(np.log(a[4].clip(1e-3)),1)-np.log(a[4].clip(1e-3)); return np.stack([np.ones_like(s),s,p,s*p/5,s*s/5,d/3,(d==0)*1.,cum],2)
def fit(x,y):
    w=np.zeros(x.shape[1])
    for _ in range(30): p=1/(1+np.exp(-(x@w).clip(-30,30))); w+=np.linalg.solve(x.T@(x*(p*(1-p)+1e-6)[:,None])+.5*np.eye(len(w)),x.T@(y-p)-.5*w)
    return w
Rs=[good(a) for a in A]; Xs=[X(a) for a in A]; C=[]
for z in range(len(A)):
    xx=[];yy=[]
    for u in range(len(A)):
        if u==z: continue
        al=np.c_[np.ones(len(Rs[u]),bool),Rs[u][:,:-1]]; al[-8:]=False; xx.append(Xs[u][al]); yy.append(Rs[u][al].astype(float))
    w=fit(np.concatenate(xx),np.concatenate(yy)); C.append(1/(1+np.exp(-Xs[z]@w)))
def best(conf,extra):
    e=1+np.cumsum(np.cumprod(conf)); r=np.r_[1/(1+extra),e/(c[2:2+len(conf)]+extra)] if len(conf) else np.array([1/(1+extra)]); k=int(r.argmax()); return k,r[k]
def run(z,policy,dr=DR,bias=1.0):
    a=A[z]; n=len(a[2]); R=Rs[z]; i=0; T=0; W=0; drafts=0; passes=0; conf=a[4] if policy=='own' else C[z]; left=None; avg=1.2; 
    while i<n-9:
        lr=0; extra=0
        if policy in('left','oracle2') and left is not None and left[1]<7:
            i0,j=left; k,lr=best(conf[i0,j:],0)
        if policy=='left' and lr>avg*bias and k>0: src,j=i0,j
        elif policy=='free': src,j=i,0; k,_=best(conf[i],0)
        else:
            src,j=i,0; extra=dr; drafts+=1; k,fr=best(conf[i],dr)
            if policy=='oracle': k=int(R[i].sum()); k=min(k,7); k=k if (1+k)/(c[k+1]+dr)>1/(1+dr) else 0
        al=(R[src,j:].sum() if j==0 or R[src,j-1] else 0); al=int(np.cumprod(R[src,j:]).sum()); got=min(k,al); T+=c[k+1]+extra; W+=got+1; passes+=1
        if extra: avg+=.1*((got+1)/(c[k+1]+extra)-avg)
        i+=got+1; nx=j+got   # the word after the accepted ones: does it equal the draft's next word?
        left=(src,nx+1) if got==k and nx<7 and R[src,nx] else None
    return W,T,drafts/passes
names=[('own confidence',('own',)),('fitted confidence',('fit',)),('fitted + left-over words',('left',)),('  only if 10 % better',('left',DR,1.1)),('  even if 10 % worse',('left',DR,.9)),('drafter free',('free',)),('knows what is right',('oracle',))]
print('answers',[(len(a[2]),round(float(r[:,0].mean()),2)) for a,r in zip(A,Rs)],'drafter',DR)
for nm,p in names:
    r=[run(z,*p) for z in range(len(A))]; print(f'{nm:26s}',' '.join('%.2f'%(w/t) for w,t,_ in r),'| all %.3f, drafts per pass %.2f'%(sum(w for w,_,_ in r)/sum(t for _,t,_ in r),np.mean([d for *_,d in r])))
