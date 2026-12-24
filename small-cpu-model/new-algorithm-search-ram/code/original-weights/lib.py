# Original model and our 4-bit file in numpy, one layer at a time
import json, os, struct, numpy as np
HF='../hf/'; OUT='../ce/out/'; DATA='../ce/data/'
D,HEADS,KVH,HD,EXPERTS,TOPK,RS,EPS=2048,32,2,128,160,16,3.66,1e-6
QD=HEADS*HD
class St:
    def __init__(s):
        s.map=json.load(open(HF+'index.json'))['weight_map']; s.f={}
    def __call__(s,name):
        p=s.map[name]
        if p not in s.f:
            b=open(HF+p,'rb'); n=struct.unpack('<Q',b.read(8))[0]; s.f[p]=(json.loads(b.read(n)),8+n,np.memmap(HF+p,np.uint8,'r'))
        h,o,m=s.f[p]; e=h[name]; a,b=e['data_offsets']; r=m[o+a:o+b]
        if e['dtype']=='BF16': return (r.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(e['shape'])
        return np.array(r.view({'F32':np.float32,'I64':np.int64}[e['dtype']])).reshape(e['shape'])
class Mcq:
    """our packed file: name -> dequantized matrix [rows][cols]"""
    def __init__(s,paths):
        s.at={}
        for p in paths:
            f=open(OUT+p,'rb'); size=os.path.getsize(OUT+p)
            while f.tell()<size:
                nm=f.read(64)
                if len(nm)<64: break
                nm=nm.split(b'\0')[0].decode(); r,c,o=struct.unpack('<3i',f.read(12)); base,=struct.unpack('<f',f.read(4)); bits=np.frombuffer(f.read(c//32),np.uint8); lv=[struct.unpack('<i64bf',f.read(72)) for _ in range(7)]; n,=struct.unpack('<Q',f.read(8))
                if f.tell()+n<=size: s.at[nm.split('@')[0]]=(p,r,c,o,base,bits,lv,f.tell(),n)
                f.seek(n,1)
    def __call__(s,name):
        p,r,c,o,base,bits,lv,at,n=s.at[name]; b=int(bits[0]); assert (bits==4).all(),name
        raw=np.fromfile(OUT+p,np.uint8,n,offset=at); lev=np.array(lv[4][1:65],np.float32); S,Gp=r//16,c//32
        sb=((Gp if o==0 else S)*16+63)//64*64
        if o==0: raw=raw.reshape(S,sb+Gp*256); sc=raw[:,:Gp*16].reshape(S,Gp,16); code=raw[:,sb:].reshape(S,Gp,16,16)
        else: raw=raw.reshape(Gp,sb+S*256); sc=raw[:,:S*16].reshape(Gp,S,16).transpose(1,0,2); code=raw[:,sb:].reshape(Gp,S,16,16).transpose(1,0,2,3)
        # code[S][G][byte 0..15][row]; column 2i = low 4 bits of byte i, window 6 bits: own 4, then the next 2
        nxt=np.concatenate([code[:,:,1:],np.zeros_like(code[:,:,:1])],2)
        w0=code&63; w1=(code>>4)|((nxt&3)<<4); q=np.empty((S,Gp,32,16),np.float32); q[:,:,0::2]=lev[w0]; q[:,:,1::2]=lev[w1]
        scale=((sc.astype(np.uint32)<<18)+(120<<23)).view(np.float32)
        return (q*scale[:,:,None,:]*base).transpose(0,3,1,2).reshape(r,c)
def norm(x,g): return x/np.sqrt((x*x).mean(1,keepdims=True)+EPS)*g
def sig(x): return 1/(1+np.exp(-x))
FREQ=5e6**(-2.0*np.arange(HD//2)/HD)
def rope(v,L):   # v [n, heads, HD], positions restart every L words
    pos=np.arange(v.shape[0])%L; a=np.outer(pos,FREQ); c=np.cos(a).astype(np.float32)[:,None]; s=np.sin(a).astype(np.float32)[:,None]; x,y=v[...,:HD//2],v[...,HD//2:]
    return np.concatenate([x*c-y*s,y*c+x*s],-1)
def attention(xn,L,q,k,v,o):
    n=len(xn); qg=(xn@q.T).reshape(n,HEADS,2,HD); K=rope((xn@k.T).reshape(n,KVH,HD),L); V=(xn@v.T).reshape(n,KVH,HD); Q=rope(qg[:,:,0].copy(),L); gate=sig(qg[:,:,1]); a=np.empty((n,HEADS,HD),np.float32); mask=np.triu(np.full((L,L),-np.inf,np.float32),1)
    for s in range(0,n,L):
        for h in range(HEADS):
            z=Q[s:s+L,h]@K[s:s+L,h//(HEADS//KVH)].T/np.float32(HD**.5)+mask; z-=z.max(1,keepdims=True); np.exp(z,z); z/=z.sum(1,keepdims=True); a[s:s+L,h]=z@V[s:s+L,h//(HEADS//KVH)]
    a*=gate; return a.reshape(n,QD)@o.T
def route(xn,gate,bias):
    s=sig(xn@gate.T); idx=np.argpartition(-(s+bias),TOPK-1,1)[:,:TOPK]; w=np.take_along_axis(s,idx,1); w=w/(w.sum(1,keepdims=True)+1e-20)*RS; return idx,w
