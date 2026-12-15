import sys, time
sys.path.insert(0,'.')
from e1c import *
d=int(sys.argv[1]); digits=int(sys.argv[2]); sd=int(sys.argv[3])
N,p,q=genN(int(digits*3.3219/2),500*d+sd)
m=iroot(N,d+1); f=[];r=N
for i in range(d): f.append(r%m); r//=m
f.append(r)
a,b=m,1
j0,s0=bestJ(f,a,b)
f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=60)
prev=None
for cmax in (1,12,60,200,600,2000):
    best=None
    for k in range(13):
        s=s1*math.exp(-3+6*k/12)
        e=exactJ2(a1,b1,N,d,s,cmax=cmax)
        if e and (best is None or e[0]<best[0]): best=e+(s,)
    print(f"d={d} seed={sd} cmax={cmax}: log2J={best[0]/L:.2f} at c={best[2]} (raw {j0/L:.2f}, descent {j1/L:.2f})",flush=True)
