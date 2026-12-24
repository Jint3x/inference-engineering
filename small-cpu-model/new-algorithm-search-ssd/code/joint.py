# joint.py LAYER PLACE (14 1): how much of a layer's rounding error can the output matrices of experts that fire together take over? Layer 14, real 4-bit file against original weights.
import numpy as np, json, struct, sys, os, time
D=2048; EH=512; N_E=160; K=16; X='states/'; layer=int(sys.argv[1]); q=int(sys.argv[2])
t0=time.time()
heads={}
def tensor(name):
    for i in range(6):
        f=f'../orig/model-0000{i}-of-00006.safetensors'
        if i not in heads:
            with open(f,'rb') as h: n=struct.unpack('<Q',h.read(8))[0]; heads[i]=(json.loads(h.read(n)),8+n)
        H,o=heads[i]
        if name in H:
            a,b=H[name]['data_offsets']; r=np.fromfile(f,np.uint8,b-a,offset=o+a); s=H[name]['shape']
            if H[name]['dtype']=='BF16': return (r.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(s)
            return r.view(np.float32).reshape(s)
    raise KeyError(name)
def scan(path):
    pos={}; f=open(path,'rb'); size=os.path.getsize(path)
    while True:
        b=f.read(64+16)
        if len(b)<80: break
        nm=b[:64].split(b'\0')[0].decode(); rows,cols,order,base=struct.unpack('<iiif',b[64:]); bits=f.read(cols//32); lv=f.read(72*7); n=struct.unpack('<Q',f.read(8))[0]
        pos[nm.split('@')[0]]=(f.tell(),rows,cols,order,base,bits[0],lv,n); f.seek(n,1)
        if f.tell()>size: break
    return pos
mc='../out/a4.mcq'; pos=scan(mc)
def quant(nm):
    at,rows,cols,order,base,b,lv,n=pos[nm]; assert b==4; d=np.fromfile(mc,np.uint8,n,offset=at); lev=np.frombuffer(lv[72*4+4:72*4+68],np.int8).astype(np.float32); G=cols//32; S=rows//16
    outer,inner=(S,G) if order==0 else (G,S); sb=(inner*16+63)//64*64; d=d.reshape(outer,sb+inner*256); sc=d[:,:inner*16].reshape(outer,inner,16); code=d[:,sb:].reshape(outer,inner,16,16)   # [.., byte, row]
    val=((sc.astype(np.uint32)<<18)+(120<<23)).view(np.float32); w=np.empty((outer,inner,16,32),np.float32); c=code.transpose(0,1,3,2); w[...,0::2]=lev[c&15]; w[...,1::2]=lev[c>>4]; w*=val[...,None]*base
    if order==1: w=w.transpose(1,0,2,3)
    return w.transpose(0,2,1,3).reshape(rows,cols)
a=[np.fromfile(f'{X}{n}.{q}',np.float16).reshape(-1,D) for n in ('rest_48.bin','calib_48.bin')]; x=np.concatenate(a).astype(np.float32); del a; x=x[(np.arange(len(x))%2048)>=8]; ntr=len(x)-2040
p=f'model.layers.{layer}.mlp.'; R=tensor(p+'gate.weight'); bias=tensor(p+'gate.e_score_correction_bias'); s=1/(1+np.exp(-(x@R.T))); top=np.argpartition(-(s+bias),K,1)[:,:K]; ws=np.take_along_axis(s,top,1); ws=ws/ws.sum(1,keepdims=True)*3.66
silu=lambda g:g/(1+np.exp(-g))
y=np.zeros((len(x),D),np.float32); yq=np.zeros_like(y); yd=np.zeros_like(y); T=[];F=[]; rel=[]
for e in range(N_E):
    r,c=np.nonzero(top==e); w=ws[r,c][:,None]; xe=x[r]; pe=f'{p}experts.{e}.'; Go,Uo,Do=[tensor(pe+k+'_proj.weight') for k in('gate','up','down')]; I=quant(f'layer{layer}.expert{e}.in'); Dq=quant(f'layer{layer}.expert{e}.down')
    if e==0: print('relative weight error in/down',np.linalg.norm(I[:EH]-Go)/np.linalg.norm(Go),np.linalg.norm(Dq-Do)/np.linalg.norm(Do),round(time.time()-t0,1),'s',flush=True)
    h=silu(xe@Go.T)*(xe@Uo.T); hq=silu(xe@I[:EH].T)*(xe@I[EH:].T); y[r]+=w*(h@Do.T); yq[r]+=w*(hq@Dq.T); yd[r]+=w*(h@Dq.T); T.append(r); F.append(w*hq)
P=f'{p}shared_experts.'; Go,Uo,Do=[tensor(P+k+'_proj.weight') for k in('gate','up','down')]; I=quant(f'layer{layer}.shared.in'); Dq=quant(f'layer{layer}.shared.down'); h=silu(x@Go.T)*(x@Uo.T); hq=silu(x@I[:EH].T)*(x@I[EH:].T); y+=h@Do.T; yq+=hq@Dq.T; yd+=h@Dq.T; T.append(np.arange(len(x))); F.append(hq)
r=y-yq; e_=lambda a:(a[ntr:]**2).sum(); tot=e_(y); print(f'layer {layer}: error of the sum {10*np.log10(e_(r)/tot):.2f} dB, of it from output matrices alone {10*np.log10(e_(y-yd)/tot):.2f} dB; words {ntr}+{len(x)-ntr}; {time.time()-t0:.0f} s',flush=True)

base=e_(r); G=[]; 
for n in (11500,23000,ntr):
    sub=np.zeros(len(x),bool); sub[ntr-n:ntr]=True; btr=(r[sub]**2).sum()
    for lam in ((3.0,) if n<ntr else (1.0,3.0)):
        R_=r.copy()
        for e in range(N_E+1):
            t=T[e]; m=sub[t]; A=F[e][m]
            if len(A)<64: continue
            C=A.T@A; C[np.diag_indices(EH)]+=lam*(A*A).sum()/EH+1e-9; dD=np.linalg.solve(C,A.T@R_[t[m]]); R_[t]-=F[e]@dD
        print(f'{n} words, ridge {lam}: error left on training words {(R_[sub]**2).sum()/btr:.3f}, on new words {e_(R_)/base:.3f}   ({time.time()-t0:.0f} s)',flush=True)
