# Ratio rule (as now) against the marginal rule: take the pass that maximises words - lambda x time, lambda = the speed of the whole run
import numpy as np
raw=np.fromfile('../ml/g5.dat',np.int32); o=0; An=[]
while o<len(raw):
    q,np_,n=raw[o:o+3]; o+=3; t=raw[o:o+n]; o+=n; r=raw[o:o+n*21].reshape(n,21); o+=n*21; s=np.clip(r[:,7:14].copy().view(np.float32).astype(float),1e-4,1-1e-4)
    H=[next((h for h in range(7) if r[i,h]!=t[i+1+h]),7) for i in range(n-9)]; An.append((s,np.array(H)))
c=np.array([1,1.46,1.78,2.12,2.47,2.78,3.08,3.28])
def adj(s): L=np.log(s/(1-s))*1.15+.25; L=L-np.array([.27,.22,0,0,0,0,0]); return 1/(1+np.exp(-L))
def run(rule,d,f=adj,lam=None):
    W=T=0; per=[]
    for s,H in An:
        E=np.c_[np.ones(len(s)),1+np.cumsum(np.cumprod(f(s),1),1)]; i=w=t=0; l=lam or 1.2
        while i<len(H):
            k=int(np.argmax(E[i]/(c+d))) if rule=='ratio' else int(np.argmax(E[i]-l*c)); a=min(k,H[i])+1; w+=a; t+=c[k]+d; i+=a
            if lam is None and rule!='ratio': l+=.05*0+0 if False else 0
        W+=w;T+=t; per.append(w/t)
    return W/T,np.array(per)
for d in (.17,.28):
    r,p=run('ratio',d); print(f'draft {d}: ratio {r:.4f} | marginal, lambda:',' '.join(f'{l}:{run("m",d,lam=l)[0]:.4f}' for l in (.8,1.,1.1,1.2,1.3,1.4,1.5,1.6,1.8)))
def adaptive(d,mem,l0=1.25,f=adj,mix=0.):
    W=T=0
    for s,H in An:
        E=np.c_[np.ones(len(s)),1+np.cumsum(np.cumprod(f(s),1),1)]; i=0; ew=l0*mem; et=mem
        while i<len(H):
            l=ew/et; v=E[i]-l*(c+d); k=int(np.argmax(v)); a=min(k,H[i])+1; W+=a; T+=c[k]+d; i+=a; g=np.exp(-(c[k]+d)/mem); ew=ew*g+a; et=et*g+c[k]+d
    return W/T
for d in (.17,.28): print(d,'adaptive',' '.join(f'{m}:{adaptive(d,m):.4f}' for m in (5,10,20,40,80,1e9)), 'raw sureness ratio %.4f'%run('ratio',d,lambda s:s)[0])
# what the best fixed number of guesses, and knowing everything, would bring
for d in (.17,):
    for k in range(8):
        W=T=0
        for s,H in An:
            i=0
            while i<len(H): a=min(k,H[i])+1; W+=a; T+=c[k]+d; i+=a
        print(k,'%.4f'%(W/T),end='  ')
print()
