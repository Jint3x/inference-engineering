import numpy as np, sys
# noise left after reading b bits of a weight, as a share of its power (about what a good 1..6 bit quantizer gives)
NB=np.array([1,0.363,0.1175,0.0345,0.0095,0.0025,0.00066])
def cheapest(p, target):          # p: power per item that hangs on it; choose depth per item so that the sum of noise is `target` with the fewest bits: bisection over the price of a bit
    lo,hi=-60.,60.
    for _ in range(45):
        mid=(lo+hi)/2; cost=p[:,None]*NB[None]+np.exp(mid)*np.arange(7); b=cost.argmin(1); n=(p*NB[b]).sum()
        if n>target: hi=mid
        else: lo=mid
    b=(p[:,None]*NB[None]+np.exp(lo)*np.arange(7)).argmin(1); return b
for f in ('ua','ub'):
    k=np.fromfile(f+'.key',np.int32).reshape(-1,3); w=np.fromfile(f+'.w',np.float32); g=np.fromfile(f+'.g',np.float32).reshape(-1,32); u=np.fromfile(f+'.h',np.float32).reshape(-1,32)
    L=k[:,0]//160; E=k[:,0]%160; S=k[:,1]; T=k[:,2]
    s=g/(1+np.exp(-g)); h=s*u
    G=np.zeros((27,64,160,512),np.float32); H=np.zeros_like(G)
    idx=(L-1,T,E); 
    for j in range(32): G[L-1,T,E,S*32+j]=(w*s[:,j])**2; H[L-1,T,E,S*32+j]=(w*h[:,j])**2
    print(f,'gate values: share above 0: %.2f, above 1: %.2f; median |silu| %.3f, mean square %.3f'%((g>0).mean(),(g>1).mean(),np.median(abs(s)),(s**2).mean()))
    U2=np.array([(u[L-1==l]**2).mean() for l in range(27)])
    for M in (1,2,5,8):
        res=[]
        for l in range(0,27,3):
            for t in range(0,64-M+1,16):
                a=G[l,t:t+M].sum(0); b=H[l,t:t+M].sum(0); used=a.sum(1)>0
                pu=(a[used]*U2[l]).ravel(); pd=b[used].ravel()
                # target: the noise with 4 bits everywhere; up rows and down columns share one budget
                p=np.concatenate([pu,pd]); d=cheapest(p,p.sum()*NB[4]); n=len(pu); hist=np.bincount(d,minlength=7)/len(d); res.append([d[:n].mean(),d[n:].mean(),d.mean()]+list(hist))
        r=np.mean(res,0); print(f' {M} words: bits up {r[0]:.2f} down {r[1]:.2f}, mean {r[2]:.2f} instead of 4; share by depth 0..6:',np.round(r[3:],2))
