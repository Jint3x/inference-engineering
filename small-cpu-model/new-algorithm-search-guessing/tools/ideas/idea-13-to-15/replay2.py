# replay.py on all 7 conversations: gain of each rule over the present one per conversation, mean and standard error
import numpy as np
exec(open('replay.py').read().split("if __name__")[0])
b=walk(base)[1]; out=[('as now',base)]+[(f'copy bar {x}',lambda i,x=x:base(i,bar=x)) for x in (2,2.25,2.5,3,99)]+[(f'agreement bar {x}',lambda i,x=x:base(i,N,bar=x)) for x in (2.25,99)]+[(f'agreement, extended, bar {x}',lambda i,x=x:base(i,N,True,bar=x)) for x in (1.75,2,2.25,2.5,99)]+[(f'extended only, bar {x}',lambda i,x=x:base(i,S,True,bar=x)) for x in (2.25,99)]
for n,f in out: v,x,q=walk(f); g=x/b-1; print(f'{n:30} {v:.4f} gain {100*g.mean():5.2f} +- {100*g.std(ddof=1)/len(g)**.5:.2f} %',x)
