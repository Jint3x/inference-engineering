# how much of a later word's input lies in the space the prompt has already shown? against a fixed space from other text
import sys
from an import *
for l in (5,14,22):
    x=np.fromfile(f'lab/agent/x{l}',np.float32).reshape(-1,2048); s=np.fromfile(f'lab/static/x{l}',np.float32).reshape(-1,2048)
    a=np.fromfile(f'lab/agent/a{l}',np.float32).reshape(-1,2048)
    C,Dd=x[8:4000],x[4100:4600]
    def basis(X): w,v=np.linalg.eigh(X.T@X/len(X)); return v[:,::-1]
    Us,Uc=basis(s[8:]),basis(C); recent=basis(x[3000:4000]); e=(Dd**2).sum()
    f=lambda U,k: round(float(((Dd@U[:,:k])**2).sum()/e),3)
    # static space first (64), then the prompt's space in what is left
    P=Us[:,:64]; Cr=C-C@P@P.T; Ur=basis(Cr); 
    print(l,'share of energy caught, k=16,32,64,128,256,512: fixed',[f(Us,k) for k in(16,32,64,128,256,512)],'prompt',[f(Uc,k) for k in(16,32,64,128,256,512)],'last 1000',[f(recent,k) for k in(16,32,64,128,256,512)],'full span of 4000: fixed 64 + prompt',[round(f(Us,64)+float((((Dd-Dd@P@P.T)@Ur[:,:k])**2).sum()/e),3) for k in (64,192)])
    m=C.mean(0); print('   mean alone',round(1-float(((Dd-m)**2).sum()/e),3))
