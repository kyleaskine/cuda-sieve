import sys, time
sys.path.insert(0,'.')
from e1c import *
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3])
rows=[]
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),500*d+sd)
    m=iroot(N,d+1)
    f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=60)
    def scan(cmax):
        return exact_scan_c(a1,b1,N,d,s1,cmax)
    def exact_scan_c(a,b,N,d,s0,cmax,span=3.0,steps=25):
        best=None
        for k in range(steps):
            s=s0*math.exp(-span+2*span*k/(steps-1))
            e=exactJ2(a,b,N,d,s,cmax=cmax)
            if e and (best is None or e[0]<best[0]): best=e+(s,)
        return best
    e1=scan(1); e12=scan(12); e60=scan(60)
    print(f"d={d} N={len(str(N))}dig seed={sd} log2J: raw={j0/L:.2f} descent={j1/L:.2f} | exact g_desc: c=1 only {e1[0]/L:.2f} | c<=12 {e12[0]/L:.2f}(c={e12[2]}) | c<=60 {e60[0]/L:.2f}(c={e60[2]})",flush=True)
