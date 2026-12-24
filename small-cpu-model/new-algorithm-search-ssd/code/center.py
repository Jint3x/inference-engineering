# How much of a layer's input is known from the word alone, or from the conversation, measured the way the quantizer shapes its errors.
# Needs states/ from grab.cpp (calib_48.bin, eval_c.bin) and the engine's data folder.
import numpy as np,sys,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
D=2048; X='states/'; C='../data/'
tc=np.fromfile(C+'calib_48.bin',np.int32)[:16384]; te=np.fromfile(C+'eval_c.bin',np.int32)
def load(f,q): return np.fromfile(f'{X}{f}.{q}',np.float16).reshape(-1,D).astype(np.float32)
def design(R,damp=0.01):
    H=(R.T@R)/len(R); H=H.astype(np.float64); H[np.diag_indices(D)]+=damp*np.trace(H)/D
    # columns are fixed from last to first: lower factor of H
    L=np.linalg.cholesky(H); return np.linalg.inv(L).astype(np.float32)*np.diag(L).astype(np.float32)[:,None]
def noise(P,R): Y=R@P.T; return (Y*Y).sum(1).mean()
def bits(a,b): return 0.5*np.log2(a/b)
names=['experts layer 3','experts layer 14','experts layer 24','attention layer 14']
def means(tok,x,lo):   # leave-one-out mean for training rows, plain mean table for others
    mu=x.mean(0); s={}; n={}
    for i,t in enumerate(tok): 
        if t in s: s[t]+=x[i]; n[t]+=1
        else: s[t]=x[i].copy(); n[t]=1
    return mu,s,n
for q in range(4):
    a=load('calib_48.bin',q); b=load('eval_c.bin',q); tr=np.r_[0:14336]; 
    keep=(np.arange(len(tc))%2048)>=8; tr=tr[keep[tr]]; ev=np.arange(14336,16384); ev=ev[keep[ev]]
    # agent text: means and design from calibration + first two conversations, test on the third
    i3=np.arange(9216+8,13824); i12=np.arange(0,9216); i12=i12[i12%4608>=8]
    for name,tx,tt,sx,st in (('mixed text',a[tr],tc[tr],a[ev],tc[ev]),('agent',np.r_[a[keep],b[i12]],np.r_[tc[keep],te[i12]],b[i3],te[i3])):
        P0=design(tx); n0=noise(P0,sx); mu=tx.mean(0); P1=design(tx-mu); n1=noise(P1,sx-mu)
        mu,s,n=means(tt,tx,0); k0=4.0   # shrink towards the overall mean
        rt=np.empty_like(tx)
        for i,t in enumerate(tt): m=n[t]-1; rt[i]=tx[i]-((s[t]-tx[i])+k0*mu)/(m+k0)
        rs=np.empty_like(sx); seen=0
        for i,t in enumerate(st):
            if t in s: rs[i]=sx[i]-(s[t]+k0*mu)/(n[t]+k0); seen+=n[t]>=8
            else: rs[i]=sx[i]-mu
        P2=design(rt); n2=noise(P2,rs)
        print(f'{names[q]:20s} {name:10s} raw energy left after token mean {(rs**2).sum()/(sx**2).sum():.3f} (overall mean {((sx-mu)**2).sum()/(sx**2).sum():.3f}) | shaped noise: plain energy/shaped {(sx**2).sum(1).mean()/n0:.2f}; bits saved by overall mean {bits(n0,n1):.3f}, by token mean {bits(n0,n2):.3f}; tokens seen 8+ times {seen/len(st):.2f}',flush=True)
        if name=='agent':   # design leaning on the first half of the same conversation
            h=2300; c=sx[:h]; f=sx[h:]; base=noise(P0,f)
            for w in (0.2,0.5,0.8):
                H=np.r_[tx*np.sqrt((1-w)/len(tx)),c*np.sqrt(w/len(c))]*np.sqrt(len(tx)+len(c)); print('    conversation share',w,'bits saved',round(bits(base,noise(design(H),f)),3),flush=True)
