# Speed of the fused draft in a replay that walks over the recorded places (every third), with the copy rule at bar 2.25
import numpy as np, sys
src=open('splice.py').read().replace("'evg.dat'","'evf.dat'"); exec(src[:src.index("d=dms/one")]); d=8.5/one; Ii=I.astype(int); E=np.load('back.npz')
own=E['own'].astype(float); perm=np.lexsort((E['I'],E['A'])); assert (E['g'][perm][:,0]==G[:,0]).all(); al1=lambda H:np.arange(7)[None]<=H[:,None]
def sureness(p,H,extra):  # cross-validated over conversations
    F=np.stack([np.ones_like(p),lg(p)]+extra+[np.broadcast_to((np.arange(7)==q)*1.,p.shape) for q in (0,1)],-1).astype(float); N=np.empty_like(p); a=al1(H); R=np.arange(7)[None]<H[:,None]
    for z in np.unique(A): m=(A!=z)[:,None]&a; b=fit(F[m],R[m].astype(float)); N[A==z]=1/(1+np.exp(-F[A==z]@b))
    Q=N[a]; Y=R[a]; return N,-(np.log(Q)*Y+np.log(1-Q)*(1-Y)).mean()
nxt=[np.searchsorted(Ii[A==z],np.arange(Ii[A==z].max()+40))+np.flatnonzero(A==z)[0] for z in range(7) if (A==z).any()]; zs={z:k for k,z in enumerate(np.unique(A))}; end={z:np.flatnonzero(A==z)[-1] for z in np.unique(A)}
def walk(N,H,bar=2.25):
    out=[]
    for z in np.unique(A):
        i=np.flatnonzero(A==z)[0]; w=t=0
        for off in range(3):
            i=np.flatnonzero(A==z)[0]+off
            while i<=end[z]:
                ok=False
                if L[i]>0 and NC[i]>0:
                    k,rt,x=pick(np.full(min(MOST,NC[i]),PC[i,kk[i]]),I[i],0); ok=k and rt*cost(1,I[i])>bar; a=min(k,HC[i])+1
                if not ok: k,rt,x=pick(N[i],I[i],d); a=min(k,H[i])+1
                w+=a; t+=x; i=nxt[zs[z]][min(Ii[i]+a,len(nxt[zs[z]])-1)]
        out.append(w/t)
    return np.array(out)
b=walk(S,HD); print('engine',b.round(3))
own=own[perm]; N0,l0=sureness(S,HD,[own/10]); g=walk(N0,HD)/b-1; print('engine words, refitted sureness: loss %.4f gain %.2f +- %.2f %%'%(l0,100*g.mean(),100*g.std(ddof=1)/len(g)**.5))
for name in ('backward','context','both'):
    f=np.load(f'fuse_{name}.npz'); o=f['o'][perm]; p=f['p'][perm]; H=np.cumprod(o==E['T'][perm],1).sum(1); N1,l1=sureness(p,H,[own/10]); g=walk(N1,H)/b-1; print(name,'loss %.4f'%l1,'gain %.2f +- %.2f %%'%(100*g.mean(),100*g.std(ddof=1)/len(g)**.5),(100*g).round(1),'words in a row %.3f from %.3f'%(H.mean(),HD.mean()))
