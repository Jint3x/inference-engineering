import numpy as np, time, json, struct, glob, sys
np.seterr(all='ignore'); l=int(sys.argv[1]); name=sys.argv[2]; D=2048
idx={}
for f in sorted(glob.glob('../hf/*.safetensors')):
    with open(f,'rb') as h: k=struct.unpack('<Q',h.read(8))[0]; j=json.loads(h.read(k))
    for n in j:
        if n!='__metadata__' and f'layers.{l}.' in n: idx[n]=(f,8+k,j[n])
def T(n):
    f,b,m=idx[f'model.layers.{l}.'+n]; a,z=m['data_offsets']
    with open(f,'rb') as h: h.seek(b+a); r=h.read(z-a)
    return ((np.frombuffer(r,np.uint16).astype(np.uint32)<<16).view(np.float32) if m['dtype']=='BF16' else np.frombuffer(r,np.float32)).reshape(m['shape'])
X=np.fromfile(f'{name}.{l}',np.float16).reshape(-1,D).astype(np.float32); N=len(X)
bn=[n for n in idx if 'gate' in n and 'experts' not in n and n.endswith(('bias','weight'))]
R=T('mlp.gate.weight'); bias=[T(n.split(f'layers.{l}.')[1]) for n in idx if 'bias' in n and 'gate' in n]; s=1/(1+np.exp(-(X@R.T))); sel=np.argsort(-(s+(bias[0] if bias else 0)),axis=1)[:,:16]
w=np.take_along_axis(s,sel,1); w/=w.sum(1,keepdims=True); o=np.argsort(-w,axis=1); w=np.take_along_axis(w,o,1); sel=np.take_along_axis(sel,o,1)
print('layer',l,'weights by rank',(w.mean(0)*100).round(1))
test=N-700; Eall=np.zeros(16); full=np.zeros((N-test,D),np.float32); B={}; 
kinds=['drop','mean','ridge all','ridge 128','ridge 64','ridge 32','near1']
err={k:np.zeros(16) for k in kinds}; cnt=np.zeros(16)
t0=time.time()
for e in range(0,160):
    if e%40==39: print(e,time.time()-t0,flush=True)
    r,c=np.where(sel==e); 
    if len(r)==0: continue
    x=X[r]; g=x@T(f'mlp.experts.{e}.gate_proj.weight').T; u=x@T(f'mlp.experts.{e}.up_proj.weight').T; y=(g/(1+np.exp(-g))*u)@T(f'mlp.experts.{e}.down_proj.weight').T
    te=r>=test; tr=~te; q=w[r,c]; full[r[te]-test]+=y[te]*q[te][:,None]
    if te.sum()==0: continue
    c1=c[te]; q1=q[te]**2; Y=y[te]
    def add(k,P): np.add.at(err[k],c1,((Y-P)**2).sum(1)*q1)
    np.add.at(Eall,c1,(Y**2).sum(1)*q1); add('drop',0); np.add.at(cnt,c1,1)
    if tr.sum()<8:
        for k in kinds[1:]: add(k,0)
        continue
    A=x[tr]; Z=y[tr]; m=A.mean(0); mz=Z.mean(0); add('mean',mz); 
    def ridge(A,Z,lam=.3):
        m=A.mean(0); mz=Z.mean(0); a=A-m; G=a@a.T; G[np.diag_indices(len(G))]+=lam*np.trace(G)/len(G); return ((x[te]-m)@a.T)@np.linalg.solve(G,Z-mz)+mz
    add('ridge all',ridge(A,Z)); 
    for S in (128,64,32): add(f'ridge {S}',ridge(A[-S:],Z[-S:]))
    n=np.argmax((x[te]@A.T)/np.linalg.norm(A,axis=1),axis=1); add('near1',Z[n])
print('energy share by rank',(Eall/Eall.sum()*100).round(1),'sum of parts / whole',(Eall.sum()/(full**2).sum()).round(2))
for k in kinds: print(f'{k:11s} left over by rank %',(err[k]/Eall*100).round(0).astype(int),' last 8 ranks vs whole output %.2f %%, all 16 %.1f %%'%(err[k][8:].sum()/(full**2).sum()*100,err[k].sum()/(full**2).sum()*100))
