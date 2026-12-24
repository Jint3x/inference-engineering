import numpy as np, sys
r=np.fromfile('evw.dat',np.int32); r=r[:len(r)//66*66].reshape(-1,11); a,i,w,q=r[:,:4].T; s=r[:,4:].copy().view(np.float32).astype(float); c=np.array([0,1,1.46,1.78,2.12,2.47,2.78,3.08,3.28]); one=33.; ms=lambda w,n:4.2+min(w,n)*2.75e-4
W=sorted(set(w.tolist()),reverse=True); print('places',(w==W[0]).sum())
rng=np.random.default_rng(0); res={}
for x in W:
    m=w==x; S=s[m]; Q=q[m]; I=i[m]; P=np.cumprod(S,1); wd=[];tm=[]
    for p,h,n in zip(P,Q,I):
        d=ms(x,n)/one; sh=c+np.arange(9)*0+n*(1.6e-5+.8e-5*np.arange(9)); e=np.r_[1,1+np.cumsum(p)]; t=sh[1:9]+d; k=int(np.argmax(e/t)); wd.append(min(k,h)+1); tm.append(t[k])
    res[x]=(np.array(wd),np.array(tm)); g=a[m]
    print(f'{x:>10}: first {np.mean(Q>0):.4f} in a row {Q.mean():.3f} words per pass-time {sum(wd)/sum(tm):.4f}  by conversation '+' '.join('%.3f'%(np.array(wd)[g==z].sum()/np.array(tm)[g==z].sum()) for z in np.unique(g)))
f=res[W[0]]
for x in W[1:]:
    b=[]; n=len(f[0]); 
    for _ in range(400): j=(rng.integers(0,n//20,n//20)[:,None]*20+np.arange(20)).ravel(); b.append((res[x][0][j].sum()/res[x][1][j].sum())/(f[0][j].sum()/f[1][j].sum()))
    print(x,'against everything: %.3f +- %.3f'%(np.mean(b),np.std(b)))
