# novelty per word: share of the input outside the space of the last 1000 words; and the same for the attention input, the hidden units of single experts
import sys
from an import *
def basis(X,k): w,v=np.linalg.eigh((X.T@X/len(X)).astype(np.float64)); return v[:,::-1][:,:k].astype(np.float32)
for l in (5,14,22):
    x,r,h,st=load('lab/agent',l); a=np.fromfile(f'lab/agent/a{l}',np.float32).reshape(-1,2048); pos=np.cumsum(r>0,0)-1
    for name,X in (('ffn input',x),('attention input',a)):
        o=[]
        for k in (64,128,256):
            q=[]
            for s in range(1000,4500,250):   # basis from the last 1000 words, renewed every 250
                U=basis(X[max(8,s-1000):s],k); Y=X[s:s+250]; q.append(1-((Y@U)**2).sum(1)/(Y**2).sum(1))
            q=np.concatenate(q); o.append((k,'mean',round(float(q.mean()),2),'10/50/90 %',np.quantile(q,[.1,.5,.9]).round(2).tolist(),'bits saved',round(float(-.5*np.log2(q).mean()),2)))
        print(l,name,*o,sep='\n    ')
    # hidden units: energy caught of h (512 wide) of one expert, weighted by router weight
    use=(r[:4000]>0).sum(0); num=np.zeros(4); den=0
    for e in np.argsort(-use)[:40:3]:
        t,H=hidden(r,h,st,e); H=H*r[t,e][:,None]; C,Y=H[(t<4000)&(t>1500)],H[t>=4000]
        if len(Y)<5 or len(C)<64: continue
        den+=(Y**2).sum(); num+=[((Y@basis(C,k))**2).sum() for k in (8,16,32,64)]
    print('    hidden units of often used experts, share caught with 8,16,32,64:',(num/den).round(2),flush=True)
