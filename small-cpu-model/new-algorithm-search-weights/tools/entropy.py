# entropy.py MODEL.mcq: how many bits of information the 4-bit codes and the 8-bit scales hold
import collections, struct, sys
import numpy as np
f=open(sys.argv[1], 'rb'); f.seek(0,2); end=f.tell(); f.seek(0)
A=collections.defaultdict(lambda:[0,0.,0.,0]); seen=collections.Counter()
def H(c): p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()
rng=np.random.default_rng(0)
while f.tell()<end:
    h=f.read(64)
    if len(h)<64: break
    nm=h.split(b'\0')[0].decode('latin1'); r,c,o=struct.unpack('3i',f.read(12)); f.read(4); bits=np.frombuffer(f.read(c//32),np.uint8); f.read(504); n,=struct.unpack('Q',f.read(8))
    kind='.'.join(x for x in nm.split('.') if not x.isdigit()); kind=''.join(ch for ch in kind if not ch.isdigit())
    if set(bits)!={4} or (rng.random()>0.03 and seen[kind]>6) : f.seek(n,1); continue
    seen[kind]+=1; d=np.frombuffer(f.read(n),np.uint8)
    if o==0:
        sb=(c//32*16+63)//64*64; bl=sb+c//32*256; x=d.reshape(r//16,bl); s=x[:,:c//32*16]; k=x[:,sb:]
    else:
        sb=(r//16*16+63)//64*64; x=d.reshape(c//32,-1); s=x[:,:r]; k=x[:,sb:]
    k=k.ravel(); q=np.bincount(k&15,minlength=16)+np.bincount(k>>4,minlength=16)
    s=s.reshape(s.shape[0],-1,16).astype(int); a=A[kind]; a[0]+=1; a[1]+=H(q); a[2]+=H(np.bincount(s.ravel()))
    rm=np.round(s.mean(axis=1 if o==0 else 0,keepdims=True)).astype(int); a[3]+=H(np.bincount((s-rm).ravel()+300))
for k,a in A.items(): print(f'{k:40s} {a[0]:4d} codes {a[1]/a[0]:.3f} bits, scale {a[2]/a[0]:.2f} of 8, minus row mean {a[3]/a[0]:.2f}')
