exec(open('cal.py').read().split("m=w==6144")[0]); exec("def fit"+open('cal.py').read().split("def fit")[1].split("F=np.stack")[0])
lg=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
V={x:(S:=s[w==x],q[w==x]) for x in W}; S,Q=V[6144]; A=a[w==6144]; I=i[w==6144]; al=np.arange(7)[None]<=Q[:,None]; R=np.arange(7)[None]<Q[:,None]
print('first word right in 6144 and in others: ',{x:(round(float(np.mean((V[x][1]>0)&(Q>0))),3),round(float(np.mean((V[x][1]>0)&(Q==0))),3)) for x in W})
dep=[np.broadcast_to((np.arange(7)==d).astype(float),S.shape) for d in (0,1)]
for name,xs in (('6144',[6144]),('+all',[6144,1<<30]),('+3072',[6144,3072]),('+all+3072',[6144,1<<30,3072]),('six',W)):
    # another view's sureness, and the product of both
    F=np.stack([np.ones_like(S)]+[lg(V[x][0]) for x in xs]+dep,-1); N=np.empty_like(S)
    for z in np.unique(A): tr=(A!=z)[:,None]&al; b=fit(F[tr],R[tr].astype(float)); N[A==z]=1/(1+np.exp(-F[A==z]@b))
    print(name,'rate %.4f'%rate(N), 'log loss %.4f'%-(np.where(R,np.log(N),np.log(1-N))[al].mean()))
