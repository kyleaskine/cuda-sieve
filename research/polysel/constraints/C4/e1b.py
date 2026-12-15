import sys, time
sys.path.insert(0,'.')
from lib import *
from e1 import J, bestJ, descent, exactJ
L=math.log(2)
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3])
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),500*d+sd)
    m=iroot(N,d+1)
    # base-m expansion, g = x - m
    f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    t=time.time()
    f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=60)
    # exact at the same g (a,b=m,1), best over skew grid
    best=None
    for k in range(-8,9):
        e=exactJ(a,b,N,d,math.exp(k*0.35))
        if best is None or e[0]<best[0]: best=e
    # exact at descent's final g
    best2=None
    for k in range(-8,9):
        e=exactJ(a1,b1,N,d,s1*math.exp(k*0.2))
        if best2 is None or e[0]<best2[0]: best2=e
    base=2*math.log2(N)/(d+1)
    print(f"d={d} dig={len(str(N))} seed={sd}: log2 J: base-m raw={j0/L:.2f} descent={j1/L:.2f} (t={tt.bit_length() if tt else 0} bits) exact@g0={best[0]/L:.2f} exact@g_desc={best2[0]/L:.2f}  ref 2log2(N)/(d+1)={base:.2f}  time={time.time()-t:.0f}s",flush=True)
