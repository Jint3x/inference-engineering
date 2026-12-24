# Exact replay: a draft at every place the agent wrote, so every rule walks the text as the engine would
import numpy as np
src=open('splice.py').read(); exec(src[:src.index("d=dms/one")]); d=dms/one; Ii=I.astype(int)
nxt={}; seg=np.zeros(len(L),int); conv=A
for i in range(len(L)-1,-1,-1): seg[i]=seg[i+1]+1 if i+1<len(L) and A[i+1]==A[i] and Ii[i+1]==Ii[i]+1 else 1
def walk(pol):
    i=0; w=np.zeros(8); t=np.zeros(8); nd=nc=0
    while i<len(L):
        a,x,kind_=pol(i); a=min(a,seg[i]); w[A[i]]+=a; t[A[i]]+=x; nd+=kind_; nc+=1; i+=a
    return w.sum()/t.sum(),(w[t>0]/t[t>0]).round(3),nd/nc
def copy(i,m=MOST): return pick(np.full(min(m,NC[i]),PC[i,kk[i]]),I[i],0) if L[i]>0 and NC[i]>0 else (0,0,0)
def base(i,sure=S,ext=False,bar=1.5):
    k,rt,t=copy(i)
    if k and rt*cost(1,I[i])>bar: return min(k,HC[i])+1,t,0
    s=sure[i]
    if ext and NX[i]: s=np.r_[s,np.full(NX[i],PX[i,ek[i]])]
    k,rt,t=pick(s,I[i],d); return min(k,HX[i] if ext else HD[i])+1,t,1
if __name__=='__main__':
    print('places',len(L),'answers',int((seg==1).sum()),'copy right',PC[0].round(3))
    for n,f in [('as now',base)]+[(f'copy bar {b}',lambda i,b=b:base(i,bar=b)) for b in (1.75,2,2.25,2.5,2.75,3,9)]+[(f'agreement, bar {b}',lambda i,b=b:base(i,N,bar=b)) for b in (2.25,2.5,9)]+[(f'agreement, extended, bar {b}',lambda i,b=b:base(i,N,True,bar=b)) for b in (2,2.25,2.5,2.75,9)]:
        v,x,q=walk(f); print(f'{n:32} {v:.4f}  drafts per pass {q:.2f} ',x)
