import numpy as np,sys
K=280;DP=4
dt=np.dtype([('h','<i4',3),('rest','<f4',2),('su','<f4',DP),('g','<i4',DP),('id','<i4',K),('z4','<f4',K),('z0','<f4',K),('d','<f4',(DP,K))])
for f in sys.argv[1:]:
    a=np.fromfile(f,dt); n=len(a); mask=np.arange(K)[None]<a['h'][:,2:3]
    z4=np.where(mask,a['z4'],-1e9).astype(float); z0=np.where(mask,a['z0'],-1e9).astype(float)
    def lsm(z,r): m=np.maximum(z.max(1),r); return m+np.log(np.exp(z-m[:,None]).sum(1)+np.exp(r-m))
    r4=a['rest'][:,0].astype(float); r0=a['rest'][:,1].astype(float)
    l0=lsm(z0,r0); p0=np.exp(z0-l0[:,None]); pr=np.exp(r0-l0); top0=z0.argmax(1); top4=z4.argmax(1)
    def kl(z,r):
        l=lsm(z,r); return (p0*np.where(mask,(z0-l0[:,None])-(z-l[:,None]),0)).sum(1)+pr*((r0-l0)-(r-l))
    base=kl(z4,r4); print(f,n,'KL4 %.4f same top %.3f'%(base.mean(),(top0==top4).mean()))
    for dep in range(DP):
        ok=a['su'][:,dep]>=0
        if ok.sum()<50: continue
        d=a['d'][:,dep].astype(float); cand=d>-1e8; ld=np.where(cand,d,np.inf).min(1); dd=np.where(cand,d,ld[:,None])-ld[:,None]
        g=a['g'][:,dep]; gi=(a['id']==g[:,None]).argmax(1)
        rows=[]
        for b in [0,.02,.05,.1,.15,.2,.3,.5,.8]:
            z=z4+b*dd*mask; k=kl(z,r4)
            l=lsm(z,r4); pg=np.exp(z[np.arange(n),gi]-l); t=z.argmax(1)
            rows.append('b%.2f KL %.4f(d%+.4f±%.4f) top0 %.3f acc %.3f samp %.3f'%(b,k[ok].mean(),(k-base)[ok].mean(),(k-base)[ok].std()/ok.sum()**.5,(t==top0)[ok].mean(),(t==gi)[ok].mean(),pg[ok].mean()))
        print('depth',dep+1,ok.sum()); print('\n'.join(rows))
