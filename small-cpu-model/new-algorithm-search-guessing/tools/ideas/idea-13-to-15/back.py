# Idea 15: the drafter's later places correct the earlier words (the unnormalised sum at the next place says how well a word fits what comes after it)
import numpy as np, json, struct, sys
r=np.fromfile('evf.dat',np.int32); r=r[:len(r)//18*18].reshape(-1,18); n=len(r)
q=np.fromfile('evf.s',np.dtype([('ids','<i4',(7,48)),('sc','<f4',(7,48)),('own','<f4',7)]))[:n]; n=len(q); r=r[:n]; A,I=r[:,0],r[:,1]
f=open('../draft/model.safetensors','rb'); hl=struct.unpack('<Q',f.read(8))[0]; hd=json.loads(f.read(hl)); f.close()
def bf(k): m=np.memmap('../draft/model.safetensors',np.uint16,'r',8+hl+hd[k]['data_offsets'][0],shape=tuple(hd[k]['shape'])); return m
W1,W2=bf('markov_head.markov_w1.weight'),bf('markov_head.markov_w2.weight'); fl=lambda a:(a.astype(np.uint32)<<16).view(np.float32)
tok={int(z):np.fromfile(f'c{z}.tok',np.int32) for z in np.unique(A)}; last=np.array([tok[z][i] for z,i in zip(A,I)]); T=np.array([tok[z][i+1:i+8] for z,i in zip(A,I)])
ids=q['ids']; sc=q['sc'].astype(np.float32)
# trans[m][i,a,b]: word a at place m, word b at place m+1
z2=fl(W2[ids.reshape(-1)]).reshape(n,7,48,256); z1=fl(W1[ids[:,:6].reshape(-1)]).reshape(n,6,48,256); first=np.einsum('ir,ibr->ib',fl(W1[last]),z2[:,0])
tr=np.einsum('imar,imbr->imab',z1,z2[:,1:],optimize=True); del z1,z2
np.savez('back.npz',ids=ids,sc=sc,first=first,tr=tr.astype(np.float16),T=T,A=A,I=I,own=q['own'],g=r[:,11:18])
print(n,'truth among the 48:',[(ids[:,m]==T[:,m:m+1]).any(1).mean().round(4) for m in range(7)])
