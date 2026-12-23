"""How well does the drafter's confidence predict acceptance, and which draft length pays? conf.py LOG..."""
import sys
rows=[]
for f in sys.argv[1:]:
    for l in open(f, errors='replace'):
        if l.startswith('TRACE'): a,*c=l.split()[1:]; rows.append((int(a),[float(x) for x in c]))
rows=[r for r in rows if len(r[1])==7]
print(len(rows),'drafts, mean accepted',round(sum(a for a,_ in rows)/len(rows),2))
bins={}
for a,c in rows:
    p=1
    for i,x in enumerate(c):
        p*=x; b=min(9,int(p*10)); n=bins.setdefault(b,[0,0,0]); n[0]+=1; n[1]+=a>i; n[2]+=p
for b in sorted(bins): n=bins[b]; print(f"  predicted {n[2]/n[0]:.2f}  real {n[1]/n[0]:.2f}  ({n[0]})")
cost={1:32,2:45.5,3:55,4:63.5,5:75,6:87,7:97,8:107}
def total(rule,draft):
    ms=tok=0
    for a,c in rows:
        k=rule(c); ms+=cost[k+1]+draft; tok+=min(a,k)+1
    return 1000*tok/ms
def by_p(t):
    def f(c):
        p=1;k=0
        for x in c:
            p*=x
            if p<t: break
            k+=1
        return k
    return f
for d in (13,10,7): print(f"draft {d} ms: fixed", ' '.join(f"{n}:{total(lambda c:n,d):.1f}" for n in range(0,8)), '| by confidence', ' '.join(f"{t}:{total(by_p(t),d):.1f}" for t in (.2,.3,.4,.5,.6,.7)))
