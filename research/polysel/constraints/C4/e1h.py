import sys, time
sys.path.insert(0,'.')
import e1
from e1c import *
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3]); ridx=int(sys.argv[4])
e1.SMAX[0]=float(2**44)
def scan(a,b,N,d,s0,cmax,span=5.0,steps=21):
    best=None
    for k in range(steps):
        s=min(s0*math.exp(-span+2*span*k/(steps-1)),e1.SMAX[0])
        e=exactJ2(a,b,N,d,s,cmax=cmax)
        if e and (best is None or e[0]<best[0]): best=e+(s,)
    return best
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),900*d+sd)
    m=iroot(N,ridx); f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    t=time.time()
    f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=80)
    e1c=scan(a1,b1,N,d,s1,1)
    e30=scan(a1,b1,N,d,s1,30)
    print(f"d={d} {len(str(N))}dig start m=N^(1/{ridx}) seed={sd}: log2J raw={j0/L:.2f} | descent={j1/L:.2f} (log2 s={math.log2(s1):.1f}) | exact same g: c=1 -> {e1c[0]/L:.2f}, c<=30 -> {e30[0]/L:.2f} (c={e30[2]}) | gap descent-exact(c<=30)={(j1-e30[0])/L:.2f} bits [{time.time()-t:.0f}s]",flush=True)
