# fair comparison, correct skew normalisation. start: base-m with m=N^(1/rootidx); g = x-m (b=1).
import sys, time
sys.path.insert(0,'.')
import e1
from e1c import *
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3]); ridx=int(sys.argv[4])
e1.SMAX[0]=float(2**44)
def scan(a,b,N,d,s0,cmax,span=4.0,steps=17):
    best=None
    for k in range(steps):
        s=s0*math.exp(-span+2*span*k/(steps-1))
        e=exactJ2(a,b,N,d,s,cmax=cmax)
        if e and (best is None or e[0]<best[0]): best=e+(s,)
    return best
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),500*d+sd+7*ridx)
    m=iroot(N,ridx); f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    t=time.time()
    f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=80)
    e_same=scan(a,b,N,d,s0,30)
    e_desc=scan(a1,b1,N,d,s1,30)
    # exact over translations of the ORIGINAL g: t in +-{0, 2^k}; also around descent's final
    best=e_desc
    for base_a in (a,a1):
        for k in range(0,int(math.log2(max(abs(base_a),2)))+1):
            for sg in (1,-1):
                tt2=sg*(2**k)
                e=scan(base_a-tt2,1,N,d,e_same[3] if base_a==a else s1,30,span=2.0,steps=5)
                if e and e[0]<best[0]: best=e
    print(f"d={d} {len(str(N))}dig m=N^(1/{ridx}) seed={sd}: log2 J raw={j0/L:.2f} descent={j1/L:.2f} | exact(c<=30) same g={e_same[0]/L:.2f}, at descent g={e_desc[0]/L:.2f}, + translation scan={best[0]/L:.2f} | ref 2log2N/(d+1)={2*math.log2(N)/(d+1):.2f} [{time.time()-t:.0f}s]",flush=True)
