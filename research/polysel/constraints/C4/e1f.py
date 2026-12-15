# skew-constrained comparison: region [-A sqrt s, A sqrt s] x [0, A/sqrt s] needs s <= A^2  -> SMAX = A^2.
import sys, time
sys.path.insert(0,'.')
import e1
from e1c import *
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3]); Abits=int(sys.argv[4])
e1.SMAX[0]=float(2**(2*Abits))
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),500*d+sd)
    m=iroot(N,d+1); f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=60)
    out=[]
    for cmax in (1,12,100,600):
        best=None
        for k in range(13):
            s=min(s1,e1.SMAX[0])*math.exp(-3+6*k/12)
            e=exactJ2(a1,b1,N,d,s,cmax=cmax)
            if e and (best is None or e[0]<best[0]): best=e+(s,)
        out.append(f"c<={cmax}:{best[0]/L:.2f}(c={best[2]},log2s={math.log2(min(best[3],e1.SMAX[0])):.1f})")
    print(f"d={d} {len(str(N))}dig A=2^{Abits} seed={sd}: raw={j0/L:.2f} (log2 s0={math.log2(s0):.1f}) descent={j1/L:.2f} | exact@g_desc "+" ".join(out),flush=True)
