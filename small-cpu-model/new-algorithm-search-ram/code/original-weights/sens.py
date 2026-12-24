# How much does the same error in the last state change the next word's distribution, word by word? tr Cov_p(output rows) from the original model's states
import sys, struct, json; sys.path.insert(0,'.')
from lib import *
b=open('../ce/small/model-00000-of-00006.safetensors','rb'); n=struct.unpack('<Q',b.read(8))[0]; h=json.loads(b.read(n)); a,c=h['lm_head.weight']['data_offsets']; m=np.memmap('../ce/small/model-00000-of-00006.safetensors',np.uint8,'r')[8+n+a:8+n+c]
H=(m.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(-1,D); H=H-H.mean(0); hn=(H*H).sum(1)
for f in ('eval_a','eval_d','eval_c'):
    x=np.memmap(DATA+f+'.hidden',np.float32,'r').reshape(-1,D); T=len(x); mask=np.fromfile(DATA+f+'.mask',np.int32) if f=='eval_c' else np.ones(T,np.int32)
    start=int(np.argmax(mask>0)) if f=='eval_c' else 0
    ids=np.arange(T) if f!='eval_c' else np.where(mask>0)[0]
    ids=ids[:3000]; s=[]; ent=[]; top=[]
    for i in range(0,len(ids),100):
        z=np.asarray(x[ids[i:i+100]])@H.T; z-=z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True); s.append(p@hn-((p@H)**2).sum(1)); top.append(p.max(1))
    s=np.maximum(np.concatenate(s),1e-9); top=np.concatenate(top); q=lambda v:0.5*np.log2(v.mean()/np.exp(np.log(v).mean()))
    fl=np.maximum(s,s.mean()*4.0**-2); fl1=np.maximum(s,s.mean()*4.0**-1)
    out=[f'{f} {len(ids)} words: top word above 0.9: {(top>.9).mean():.2f}, above 0.99: {(top>.99).mean():.2f}; bits by word: free {q(s):.2f}, at most 2 bits down {q(fl):.2f}, at most 1 down {q(fl1):.2f}']
    for M in (3,5):
        g=fl[:len(fl)//M*M].reshape(-1,M).sum(1); out.append(f'{M} words together, at most 2 down: {q(g):.2f}')
    print('; '.join(out))
    np.save(f+'.sens.npy',np.stack([ids,s,top]))
