# For every candidate of every place: the longest run of words before it that stood before the same word earlier in the text, and how often.
# Only the first place's prefix is certain; for places m>0 the drafted words (engine's own guesses) serve as prefix, so the features are made while walking
import numpy as np, pickle
d=np.load('back.npz'); A,I=d['A'],d['I']; MAXO=8
tok={int(z):np.fromfile(f'c{z}.tok',np.int32).tolist() for z in np.unique(A)}
class Ctx:   # next words after each run of 1..MAXO words, newest last
    def __init__(s,t): s.t=t; s.n=0; s.m=[{} for _ in range(MAXO+1)]
    def to(s,i):    # index everything up to and including place i
        while s.n<=i:
            j=s.n; w=s.t[j]
            for o in range(1,MAXO+1):
                if j-o<0: break
                c=s.m[o].setdefault(tuple(s.t[j-o:j]),{}); c[w]=c.get(w,0)+1
            s.n+=1
def feats(c,hist,ids):   # per candidate: longest order, share among the followers at that order
    o1=np.zeros(48,np.float32); sh=np.zeros(48,np.float32); pos={int(w):k for k,w in enumerate(ids)}
    for o in range(1,MAXO+1):
        f=c.m[o].get(tuple(hist[-o:]))
        if not f: break
        tot=sum(f.values())
        for w,q in f.items():
            k=pos.get(w)
            if k is not None: o1[k]=o; sh[k]=q/tot
    return o1,sh
