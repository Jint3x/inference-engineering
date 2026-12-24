import numpy as np, sys
r=np.fromfile('evg.dat',np.int32); r=r[:len(r)//18*18].reshape(-1,18); r=r[np.lexsort((r[:,1],r[:,0]))]; A,I=r[:,0],r[:,1]; S=r[:,4:11].copy().view(np.float32).astype(float); G=r[:,11:18]
Cc=[0,1,1.46,1.78,2.12,2.47,2.78,3.08,3.28,3.6,3.9]; c=np.array(Cc+[3.9+.25*(M-10) for M in range(11,34)]); one=33.; dms=4.2+6144*2.75e-4
kind=lambda n:0 if n<6 else 1 if n<9 else 2 if n<16 else 3 if n<32 else 4
MOST=24; rows=[]
for z in np.unique(A):
    t=np.fromfile(f'c{z}.tok',np.int32).tolist(); last={}; at=-1; L=0; want={int(i):k for k,i in enumerate(I) if A[k]==z}
    for j in range(len(t)):
        if at>=0 and t[at+1]==t[j]: at+=1; L+=1
        else: at=-1; L=0
        if j>=3:
            k=tuple(t[j-3:j+1])
            if at<0 and k in last:
                p=last[k]; n=0
                while n<64 and p-n>=0 and t[p-n]==t[j-n]: n+=1
                at=p; L=n
            last[k]=j
        if j in want:
            k0=want[j]; g=G[k0].tolist(); truth=t[j+1:j+1+MOST]; cp=[]; 
            if at>=0:
                p=at+1
                while len(cp)<MOST and p<=j: cp.append(t[p]); p+=1
            # after the draft: the place whose last words match text + draft
            hist=t[max(0,j-63):j+1]+g; ex=[]; EL=0; k=tuple(hist[-4:])
            if k in last:
                p=last[k]; n=0
                while n<64 and n<len(hist) and p-n>=0 and t[p-n]==hist[-1-n]: n+=1
                EL=n; q=p+1
                while len(ex)<MOST-7 and q<=j: ex.append(t[q]); q+=1
            hit=lambda x: next((a for a in range(len(x)) if a>=len(truth) or x[a]!=truth[a]),len(x))
            agree=[(1 if cp[d]==g[d] else -1) if d<len(cp) and cp[:d]==g[:d] else 0 for d in range(7)]
            rows.append((k0,L if at>=0 else 0,hit(cp),len(cp),hit(g),EL,hit(g+ex),len(ex),agree))
K0=np.array([x[0] for x in rows]); assert (K0==np.sort(K0)).all(); L=np.array([x[1] for x in rows]); HC=np.array([x[2] for x in rows]); NC=np.array([x[3] for x in rows]); HD=np.array([x[4] for x in rows]); EL=np.array([x[5] for x in rows]); HX=np.array([x[6] for x in rows]); NX=np.array([x[7] for x in rows]); AG=np.array([x[8] for x in rows]); I=I[K0].astype(float); S=S[K0]; A=A[K0]
def cost(M,n): return c[M]+n*(1.6e-5+.8e-5*M)
def pick(sure,n,extra):
    p=np.cumprod(sure); e=np.r_[1,1+np.cumsum(p)]; t=cost(np.arange(1,len(e)+1),n)+extra; k=int(np.argmax(e/t)); return k,(e/t)[k],t[k]
lg=lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
def fit(x,y):
    b=np.zeros(x.shape[1])
    for _ in range(30): p=1/(1+np.exp(-x@b)); H=(x*(p*(1-p))[:,None]).T@x+1e-2*np.eye(len(b)); b+=np.linalg.solve(H,x.T@(y-p))
    return b
al=np.arange(7)[None]<=HD[:,None]; R=np.arange(7)[None]<HD[:,None]; LL=np.broadcast_to(np.log(np.maximum(L,4)/4)[:,None],S.shape)
F=np.stack([np.ones_like(S),lg(S),AG==1,(AG==1)*LL,AG==-1,(AG==-1)*LL]+[np.broadcast_to((np.arange(7)==d)*1.,S.shape) for d in (0,1)],-1).astype(float); N=np.empty_like(S)
kk=np.array([kind(x) for x in L]); ek=np.array([kind(x) for x in EL]); PC=np.zeros((len(L),5)); PX=np.zeros((len(L),5))
for z in np.unique(A):
    tr=A!=z; m=tr[:,None]&al; b=fit(F[m],R[m].astype(float)); N[A==z]=1/(1+np.exp(-F[A==z]@b))
    for k in range(5):
        s=tr&(L>0)&(kk==k); PC[A==z,k]=np.minimum(HC,24)[s].sum()/max(1,(np.minimum(HC,24)+(HC<NC))[s].sum())
        s=tr&(NX>0)&(ek==k)&(HD==7); PX[A==z,k]=(HX-7)[s].sum()/max(1,((HX-7)+(HX-7<NX))[s].sum())
print('agreement weights',b.round(2)); print('copy right',PC[0].round(3),'after the draft',PX[0].round(3),'draft all right',np.mean(HD==7).round(3),'and extension there',np.mean((HD==7)&(NX>0)).round(3),'of length right',(HX-7)[(HD==7)&(NX>0)].mean().round(2))
d=dms/one
def run(pol):
    W=T=0; W_={}
    for i in range(len(L)):
        w,t=pol(i); W+=w; T+=t; a=W_.setdefault(A[i],[0,0]); a[0]+=w; a[1]+=t
    return W/T,[round(a[0]/a[1],3) for a in W_.values()]
def base(i,sure=S,ext=False,copy=True,bar=1.5):
    if copy and L[i]>0:
        k,rt,t=pick(np.full(min(MOST,NC[i]),PC[i,kk[i]]),I[i],0)
        if k and rt*cost(1,I[i])>bar: return min(k,HC[i])+1,t
    s=sure[i]
    if ext and NX[i]: s=np.r_[s,np.full(NX[i],PX[i,ek[i]])]
    k,rt,t=pick(s,I[i],d); return min(k,HX[i] if ext else HD[i])+1,t
P=[('drafter only',lambda i:base(i,copy=False)),('as now',base)]+[(f'copy bar {b}',lambda i,b=b:base(i,bar=b)) for b in (1.75,2,2.25,2.5,3)]+[(f'agreement, extended, bar {b}',lambda i,b=b:base(i,N,True,bar=b)) for b in (1.5,2,2.25,2.5,3)]+[('agreement, extended, no plain copy',lambda i:base(i,N,True,copy=False)),('agreement, bar 2.25',lambda i:base(i,N,bar=2.25))]
for n,f in P: v,x=run(f); print(f'{n:36} {v:.4f}',' '.join('%.3f'%y for y in x))
