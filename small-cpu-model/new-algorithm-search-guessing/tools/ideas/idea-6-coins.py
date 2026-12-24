exec(open('sim.py').read().split("print(sys.argv[1]")[0]); TD=.7 if T>.7 else .5
c=np.array([0,1,1.46,1.78,2.12,2.47,2.78,3.08,3.28]); DRAFT=float(sys.argv[3]); R=60000; MOST=7
nr=[np.array([np.searchsorted(D[k][0],i) for i in range(n)]).clip(0,len(D[k][0])-1) for k in range(DP)]
def draw(rows,k,u,scheme):   # rows: record rows at depth k. Returns features and the chance / outcome of acceptance
    ok,d,su=D[k]; p=P[ok[rows]]; m=np.arange(len(rows))
    if scheme=='top': w=d[rows].argmax(1); q=np.ones(len(rows)); 
    else: Q=q_of(d[rows],TD); w=(np.cumsum(Q,1)<rng.random((len(rows),1))).sum(1).clip(0,K-1); q=Q[m,w]
    Qt=q_of(d[rows],1.0); a_=np.minimum(1,p[m,w]/q); return a_, np.log(q.clip(1e-6)), np.log(Qt[m,w].clip(1e-6)), lit(su[rows])
def feats(lq,lt,s,u,k,coin):
    F=[np.ones_like(s),s,s*s/10,lq,lt,lq*s/5,lt*s/5,lt*lt/5]+[np.full_like(s,j==k) for j in range(1,DP)]
    if coin: l=lit(u.clip(1e-4,1-1e-4)); F+=[l,l*l/5,l*s/5,l*lq/5,l*lt/5,np.log(u.clip(1e-4))]
    return np.stack(F,1)
def fit(X,y):
    w=np.zeros(X.shape[1])
    for _ in range(25): p=1/(1+np.exp(-(X@w).clip(-30,30))); w+=np.linalg.solve(X.T@(X*(p*(1-p)+1e-6)[:,None])+1e-2*np.eye(len(w)),X.T@(y-p)-1e-2*w)
    return w
half=np.arange(n)%400<200; tr=np.where(half)[0]; te=np.where(~half)[0]; start=rng.choice(te[te<n-8],R)
print(sys.argv[1],'T',T,'drafter costs',DRAFT,'of a one-word pass')
def run(sch,coin,oracle=False,raw=False):
    X=[];y=[]
    for k in range(DP):
        r=np.where(half[D[k][0]])[0]; r=np.repeat(r,20); u=rng.random(len(r)); a_,lq,lt,s=draw(r,k,u,sch); X.append(feats(lq,lt,s,u,k,coin)); y.append((u<a_).astype(float))
    w=fit(np.concatenate(X),np.concatenate(y)); C=np.zeros((R,MOST)); A=np.zeros((R,MOST),bool)
    for k in range(MOST):
        kk=min(k,DP-1); r=nr[kk][(start+k).clip(0,n-1)]; u=rng.random(R); a_,lq,lt,s=draw(r,kk,u,sch); A[:,k]=u<a_; C[:,k]=1/(1+np.exp(-s)) if raw else 1/(1+np.exp(-feats(lq,lt,s,u,kk,coin)@w))
    if oracle: C=A.astype(float)
    e=1+np.cumsum(np.cumprod(C,1),1); rate=np.concatenate([np.full((R,1),1/(1+DRAFT)),e/(c[2:MOST+2]+DRAFT)],1); take=rate.argmax(1); good=np.cumprod(A,1).sum(1); words=1+np.minimum(good,take); cost=c[take+1]+DRAFT; return words.sum()/cost.sum(), take.mean(), A[:,0].mean()
for nm,args in (('now: best word, own confidence',('top',0,0,1)),('best word, fitted confidence',('top',0)),('best word, coin known',('top',1)),('coupling, fitted confidence',('mix',0)),('coupling, coin known',('mix',1)),('coupling, oracle',('mix',1,1))):
    r=run(*args); print(f'{nm:34s} speed {r[0]:.3f} x one by one, checks {r[1]:.2f} guesses, first right {r[2]:.3f}')
