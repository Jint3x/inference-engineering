# Expert error with bits read by depth, against our 4-bit file, on real inputs. nested.py LAYER EXPERTS
import sys, time; sys.path.insert(0,'.')
from lib import *
l=int(sys.argv[1]); n_exp=int(sys.argv[2])
S=St(); Q=Mcq(['a4.mcq'])
X=np.fromfile(f'cal.{l}.x',np.float32).reshape(-1,D); W=np.fromfile(f'cal.{l}.w',np.float32).reshape(-1,160)[:len(X)]
Xe=np.fromfile(f'ev.{l}.x',np.float32).reshape(-1,D); We=np.fromfile(f'ev.{l}.w',np.float32).reshape(-1,160)[:len(Xe)]
# nested codebook for a unit normal: every cell is cut where the squared error falls most, values are the cell means
z=np.sort(np.random.default_rng(0).standard_normal(1000000)); c1=np.concatenate([[0],np.cumsum(z,dtype=np.float64)])
def split(a,b):
    if b-a<4: return (a+b)//2
    k=np.arange(a+1,b,max(1,(b-a)//2000)); return k[np.argmax((c1[k]-c1[a])**2/(k-a)+(c1[b]-c1[k])**2/(b-k))]
cells=[[0,len(z)]]; LEV=[np.zeros(1,np.float32)]; CUT=[]   # cells per depth, as borders
for d in range(6):
    b=cells[-1]; cut=[split(b[i],b[i+1]) for i in range(len(b)-1)]; CUT.append(np.array([z[c] for c in cut],np.float32)); nb=sorted(b+cut); cells.append(nb); LEV.append(np.array([(c1[nb[i+1]]-c1[nb[i]])/(nb[i+1]-nb[i]) for i in range(len(nb)-1)],np.float32))
NOISE=np.array([1-sum((LEV[d]**2)*np.diff(cells[d])/len(z)) for d in range(7)]); print('noise by depth of the nested codebook',np.round(NOISE,4))
def refine(v,code,d): return 2*code+(v>=CUT[d][code])   # d: depth before
def gptq_rows(w,scale,U,damp_done=True):
    """w [rows][D]; depths one after another, children of the code chosen before; errors are pushed to the later columns. Returns weights per depth"""
    out=[np.zeros_like(w)]; code=np.zeros(w.shape,np.int32); B=128
    for d in range(6):
        R=w.copy(); q=np.empty_like(w); nc=np.empty_like(code)
        for a in range(0,D,B):
            for j in range(a,min(D,a+B)):
                v=R[:,j]/scale; c=refine(v,code[:,j],d); nc[:,j]=c; q[:,j]=LEV[d+1][c]*scale; e=(R[:,j]-q[:,j])/U[j,j]; R[:,j+1:a+B]-=np.outer(e,U[j,j+1:a+B]); R[:,j]=e
            R[:,a+B:]-=R[:,a:a+B]@U[a:a+B,a+B:]
        code=nc; out.append(q)
    return out
def upper(H,damp=0.01):
    H=H+np.eye(len(H),dtype=np.float64)*damp*np.trace(H)/len(H); I=np.linalg.inv(H); return np.linalg.cholesky(I).T.astype(np.float32)   # upper triangular U with inv(H)=U^T U
t=time.time(); H=(X.T@X).astype(np.float64)/len(X); U=upper(H); print('calibration words',len(X),'time %.0f'%(time.time()-t))
use=np.argsort(-(We>0).sum(0))[[int(i) for i in np.linspace(5,120,n_exp)]]; rows={}
tot={}
def add(k,v): tot[k]=tot.get(k,0)+v
P=f'model.layers.{l}.mlp.experts.'
G_=[S(P+f'{e}.gate_proj.weight') for e in use]; U_=[S(P+f'{e}.up_proj.weight') for e in use]; Dn=[S(P+f'{e}.down_proj.weight') for e in use]
allup=np.concatenate(U_); su=allup.std(1); t=time.time(); nu=gptq_rows(allup,su,U); print('up rows quantized %.0f s'%(time.time()-t)); plain=[]
code=np.zeros(allup.shape,np.int32); plain=[np.zeros_like(allup)]
for d in range(6): code=refine(allup/su[:,None],code,d); plain.append(LEV[d+1][code]*su[:,None])
C=X[::7]; true=C@allup.T
for nm,f in (('compensated',nu),('plain',plain)): print(' up error / signal by depth,',nm,np.round([float(((C@q.T-true)**2).sum()/(true**2).sum()) for q in f],4))
data=[]
for i,e in enumerate(use):
    x=Xe[We[:,e]>0]; w=We[We[:,e]>0,e][:,None]; g=x@G_[i].T; s=g*sig(g); u=x@U_[i].T; h=s*u; y=w*(h@Dn[i].T); add('signal',(y**2).sum())
    qi=Q(f'layer{l}.expert{e}.in'); qd=Q(f'layer{l}.expert{e}.down'); gq=x@qi[:512].T; uq=x@qi[512:].T; sq=gq*sig(gq)
    err=lambda s_,u_,dd: ((w*((s_*u_)@dd.T)-y)**2).sum()
    add('4 bits: all',err(sq,uq,qd)); add('4 bits: gate only',err(sq,u,Dn[i])); add('4 bits: up only',err(s,uq,Dn[i])); add('4 bits: down only',err(s,u,qd)); add('up signal',(u**2).sum()); add('up err',((uq-u)**2).sum())
    dn=Dn[i]; sd=dn.std(0); cd=np.zeros(dn.shape,np.int32); nd=[np.zeros_like(dn)]
    for d in range(6): cd=refine(dn/sd,cd,d); nd.append(LEV[d+1][cd]*sd)
    data.append((x,w,sq,s,u,y,nd,Dn[i],sd,su[i*512:(i+1)*512],[q[i*512:(i+1)*512] for q in nu]))
for k in list(tot): print(f'{k:22s} {tot[k]/tot["signal"]:.5f}')
A=np.arange(7)
for lam in 2.0**np.arange(-25,-18.9,0.5):
    r={}; 
    def ad(k,v): r[k]=r.get(k,0)+v
    for x,w,sq,s,u,y,nd,d0,sd,s_u,nus in data:
        xx=(x**2).sum(1,keepdims=True); nd2=(d0**2).sum(0); pu=(w*sq)**2*xx*0.35*(s_u**2)*nd2; bu=(pu[...,None]*NOISE+lam*A).argmin(-1)
        un=np.zeros_like(u); 
        for b in range(1,7): un+=np.where(bu==b,x@nus[b].T,0)
        hn=sq*un; pd=(w*hn)**2*nd2; bd=(pd[...,None]*NOISE+lam*A).argmin(-1); yn=0; yd=0
        for b in range(1,7): m=bd==b; yn=yn+w*((hn*m)@nd[b].T); yd=yd+w*((s*u*m)@nd[b].T)
        ad('all',((yn-y)**2).sum()); ad('up',((w*((s*un)@d0.T)-y)**2).sum()); ad('down',((yd-y)**2).sum()); ad('n',bu.size); ad('bu',bu.sum()); ad('bd',bd.sum())
    print('price %.1e: up %.2f bits, down %.2f, mean %.2f; error all %.5f, up only %.5f, down only %.5f'%(lam,r['bu']/r['n'],r['bd']/r['n'],(r['bu']+r['bd'])/2/r['n'],r['all']/tot['signal'],r['up']/tot['signal'],r['down']/tot['signal']))
