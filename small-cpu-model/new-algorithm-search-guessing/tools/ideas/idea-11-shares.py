import numpy as np
f=open('sp.dat','rb'); R={}
while (h:=f.read(4)):
    b=int(np.frombuffer(h,np.int32)[0]); a=np.frombuffer(f.read(28*b*32*4),np.float32).reshape(28,b,32); R.setdefault('4k' if b<200 else '12k',[]).append(a)
for k,v in R.items():
    print(k,'context,',len(v),'words')
    for size,n in ((32,1),(256,8)):
        for eps in (1e-3,1e-4,1e-5,1e-6):
            row=[];tile=[];lost=[];lay=[]
            for a in v:
                b=a.shape[1]//n*n; p=np.exp(a-a.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); q=p[:,:b].reshape(28,b//n,n,32).sum(2); off=q<eps/ (b//n)   # all dropped blocks together at most eps
                row.append(off.mean()); lay.append(off.mean((1,2))); lost.append((q*off).sum(1).max()); t=off.reshape(28,b//n,2,16); tile.append(t.all(3).mean())
            print(f'  blocks of {size}, at most {eps:g} of a head left out: rows skippable {np.mean(row):.3f}, whole tiles of 16 heads {np.mean(tile):.3f}, by layer '+' '.join('%.2f'%x for x in np.mean(lay,0)[::3]))
print('layer 27: block with the most weight, its share, per key head')
for k,v in R.items():
    for a in v[:3]:
        x=a[27]; p=np.exp(x-x.max(0)); p/=p.sum(0); print(k,'a',p.argmax(0)[:16].tolist(),p.max(0)[:16].min().round(6),'b',p.argmax(0)[16:].tolist(),p.max(0)[16:].min().round(6), 'raw', x[:3,20], x[-1,20])
