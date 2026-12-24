# how unequal are the 16 x 512 column coefficients of a word, and what does filling by need save?
import sys
from an import *
import time
K=np.array([1,.363,.1188,.0374,.0115,.0035,.00104])  # error of a Gaussian weight with 0..6 bits
gain=K[:-1]-K[1:]                                     # what the next bit removes
rng=np.random.default_rng(0)
for l in (5,14,22):
    x,r,h,st=load('lab/agent',l); n=len(x)
    toks=np.sort(rng.choice(np.arange(600,n),48,replace=False)); pos=np.cumsum(r>0,0)-1
    norm=np.stack([np.linalg.norm(exp(l,e,'down_proj'),axis=0) for e in range(160)])
    out=[];sg=[]
    for T in (1,2,4):
        res=[]
        for t in toks[:24]:
            C={}
            for q in range(t,min(n,t+T)):
                for e in np.flatnonzero(r[q]>0):
                    c=(r[q,e]*h[st[e]+pos[q,e]]*norm[e])**2
                    C[e]=C.get(e,0)+c              # errors of several words add up: value of a column is the sum
            c=np.concatenate(list(C.values())); target=K[4]*c.sum()
            # greedy: buy the bits with most value until the error is that of 4 bits everywhere
            v=(c[:,None]*gain).ravel(); o=np.argsort(-v); left=c.sum()-np.cumsum(v[o]); m=np.searchsorted(-left,-target)+1
            b=np.bincount(o[:m]//6,minlength=len(c)); res.append([m/len(c),(b==0).mean(),(b>=5).mean()])
        out.append(np.mean(res,0).round(2))
    c=np.concatenate([(r[t,e]*h[st[e]+pos[t,e]]*norm[e])**2 for t in toks for e in np.flatnonzero(r[t]>0)]); s=np.sort(c)[::-1]
    w=np.sort(r[toks],1)[:,::-1][:,:16].mean(0)
    print(l,'bits per weight at 4-bit error for 1,2,4 words [bits, share 0 bits, share >=5]:',[list(map(float,o)) for o in out],'top 10% columns hold',round(float(s[:len(s)//10].sum()/s.sum()),2),'router weights',w[[0,1,3,7,15]].round(3))
