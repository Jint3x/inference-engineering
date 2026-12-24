"""The replay with measured pass times (sim2.py), next to the built-in ones. Needs rec_out/ from rec.cpp and the two outputs of stairs.cpp in res/."""
import sim2 as s, numpy as np
names=[f"p{q}" for q in range(5)]+["a0","a1","a2"]; R={n:s.load("rec_out/"+n) for n in names}
for d in (.22,.35):
    s.DRAFT=d
    for k in (0,1):
        s.KNOWS=k
        for t,o in (("no guesses",dict(copy=None,draft=False)),("engine",{}),("drafter only",dict(copy=None)),("bursts 12",dict(most=12)),("oracle",dict(oracle=True)),("reuse",dict(reuse=True))):
            v={n:s.run(x,**o)[0] for n,x in R.items()}; print(d,"measured table" if k else "old table     ",f"{t:13}"," ".join(f"{n} {x:.2f}" for n,x in v.items()),"mean %.3f"%np.mean(list(v.values())))
