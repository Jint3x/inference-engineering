exec(open('evp.py').read().split("rng=np.random")[0])
m=w==6144; S=s[m]; Q=q[m]; A=a[m]; I=i[m]
lg=lambda p: np.log(p/(1-p)); al=np.arange(7)[None]<=Q[:,None]; R=np.arange(7)[None]<Q[:,None]; X=lg(np.clip(S,1e-4,1-1e-4))
for d in range(7): z=al[:,d]; print(d+1,'said %.3f was %.3f n %d'%(S[z,d].mean(),R[z,d].mean(),z.sum()),end=' | ')
print(); B=[0,.2,.4,.6,.8,.9,.97,1.01]
for l,h in zip(B,B[1:]): z=al&(S>=l)&(S<h); print('%.2f-%.2f said %.3f was %.3f n %d'%(l,h,S[z].mean(),R[z].mean(),z.sum()),end=' | ')
print()
def fit(x,y):
    b=np.zeros(x.shape[1])
    for _ in range(30): p=1/(1+np.exp(-x@b)); H=(x*(p*(1-p))[:,None]).T@x+1e-3*np.eye(len(b)); b+=np.linalg.solve(H,x.T@(y-p))
    return b
def rate(P):
    P=np.cumprod(P,1); M=np.arange(1,9); t=c[1:9][None]+I[:,None]*(1.6e-5+.8e-5*M)+ms(6144,1e5)/one; k=np.argmax((np.c_[np.ones(len(P)),1+np.cumsum(P,1)])/t,1); r=np.arange(len(P)); return (np.minimum(k,Q)+1).sum()/t[r,k].sum()
F=np.stack([np.ones_like(X),X]+[np.broadcast_to((np.arange(7)==d).astype(float),X.shape) for d in (0,1)],-1); N=np.empty_like(S)
for z in np.unique(A):
    tr=(A!=z)[:,None]&al; b=fit(F[tr],R[tr].astype(float)); N[A==z]=1/(1+np.exp(-F[A==z]@b)); print(z,b.round(3))
print('rate now %.4f refitted %.4f knowing the outcome %.4f'%(rate(S),rate(N),rate(R*.999+5e-4)))
