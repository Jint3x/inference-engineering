"""Two outputs of faithful.cpp for the same text, side by side: compare_faithful.py FIRST SECOND"""
import numpy as np, sys
a, b = (np.loadtxt(p) for p in sys.argv[1:3]); assert (a[:, 1] == b[:, 1]).all()
print("place        log prob, first and second   entropy   rank>=40    outside the 0.95 nucleus   mean |difference|")
for lo in range(0, len(a), 1500):
    x, y = a[lo:lo+1500], b[lo:lo+1500]
    print(f"{int(x[0,0]):5}-{int(x[-1,0]):5}   {x[:,2].mean():.4f} {y[:,2].mean():.4f}   {x[:,3].mean():.4f} {y[:,3].mean():.4f}   {(x[:,4]>=40).sum()} {(y[:,4]>=40).sum()}   {(x[:,5]>=.95).sum()} {(y[:,5]>=.95).sum()}   {abs(x[:,2]-y[:,2]).mean():.4f}")
