import sys, time
sys.path.insert(0,'.')
from lib import *
from e1 import J, bestJ, descent
L=math.log(2)
def exactJ2(a,b,N,d,s,cmax=12):
    import e1
    s=min(s,e1.SMAX[0])
    fr=Fraction(s).limit_denominator(2000)
    r=best_f(a,b,N,d,fr.numerator,fr.denominator,cmax=cmax)
    if r is None: return None
    ph,f,c=r
    return 0.5*math.log(ph)+lognorm([-a,b],float(fr)), f, c
def exact_scan(a,b,N,d,s0,span=3.0,steps=25):
    best=None
    for k in range(steps):
        s=s0*math.exp(-span+2*span*k/(steps-1))
        e=exactJ2(a,b,N,d,s)
        if e and (best is None or e[0]<best[0]): best=e+(s,)
    return best
if __name__=='__main__':
    d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3])
    for sd in range(seeds):
        N,p,q=genN(int(digits*3.3219/2),500*d+sd)
        m=iroot(N,d+1)
        f=[];r=N
        for i in range(d): f.append(r%m); r//=m
        f.append(r)
        a,b=m,1
        j0,s0=bestJ(f,a,b)
        t=time.time()
        f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=60)
        e0=exact_scan(a,b,N,d,s0)
        e1=exact_scan(a1,b1,N,d,s1)
        # exact + translation scan: g' = x-(m-t): (a-t, 1), t over +-2^k*... around 0
        bt=e0
        for k in range(0,int(math.log2(m))+1):
            for sg in (1,-1):
                tt2=sg*(2**k)
                e=exact_scan(a-tt2,1,N,d,e0[3] if e0 else s0,span=1.0,steps=5)
                if e and e[0]<bt[0]: bt=e
        ref=2*math.log2(N)/(d+1)
        print(f"d={d} N={len(str(N))}dig seed={sd} log2J: raw base-m={j0/L:.2f} | local descent(from raw)={j1/L:.2f} | EXACT same g as raw={e0[0]/L:.2f}(c={e0[2]}) | EXACT at descent's g={e1[0]/L:.2f}(c={e1[2]}) | EXACT best over translations 2^k={bt[0]/L:.2f}(c={bt[2]}) | ref 2*log2N/(d+1)={ref:.2f} [{time.time()-t:.0f}s]",flush=True)
