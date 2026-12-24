import os,sys,time
from concurrent.futures import ThreadPoolExecutor
B=int(sys.argv[1])<<10; Q=int(sys.argv[2]); lim=float(sys.argv[3])
for p in sys.argv[4:]:
    t=time.time(); f=os.open(p,os.O_RDONLY); n=os.fstat(f).st_size; done=[0]
    def rd(o):
        if time.time()-t>lim: return
        os.preadv(f,[bytearray(B)],o); done[0]+=B
    with ThreadPoolExecutor(Q) as e: list(e.map(rd,range(0,n,B)))
    print(p[-28:],done[0]>>20,'of',n>>20,'MB in',round(time.time()-t,1),'s =',round(done[0]/1e6/(time.time()-t)),'MB/s',flush=True)
