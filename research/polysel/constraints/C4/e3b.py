# Count test in the regime G >> N^(1/(d+1)) (no resultant-bound truncation): exact lambda1 of L_{a/b} vs volume (Minkowski-Siegel) prediction
import sys, time, random
sys.path.insert(0,'.')
from lib import *
import numpy as np
d=int(sys.argv[1]); digits=int(sys.argv[2]); ns=int(sys.argv[3]); gexp=float(sys.argv[4])
N,p,q=genN(int(digits*3.3219/2),99+d)
rng=random.Random(12)
Mf=np.array(gram_float(d,1.0)); detM=np.linalg.det(Mf)
n=d+1; Vn=math.pi**(n/2)/math.gamma(n/2+1)
Gbig=int(N**gexp)
vals=[]; t=time.time()
Mi=gram_int(d,1,1); Lc=Mi[0][0]*(2*d+1)//4
for k in range(ns):
    while True:
        a=rng.randrange(1,Gbig); b=rng.randrange(1,Gbig)
        if gcd(a,b)==1 and gcd(b,N)==1: break
    rows=lattice_basis(a,b,N,d)
    mult=1
    while True:
        out,_=svp_exact(rows,d,1,1,mult=mult)
        good=[(ph,v) for ph,v in out if v[d]!=0 and sum(v[i]*a**i*b**(d-i) for i in range(d+1))!=0]
        if good: break
        mult*=2
        if mult>64: raise SystemExit("blowup")
    vals.append(good[0][0]/Lc)
vals=np.array(vals)
lam=lambda x: Vn*x**(n/2)/(2*math.sqrt(detM)*N)
print(f"d={d} N={len(str(N))} digits, (a,b) up to N^{gexp} (=10^{math.log10(Gbig):.1f}), {ns} samples, {time.time()-t:.0f}s")
for qt in (0.02,0.05,0.1,0.25,0.5,0.75,0.9):
    x=np.quantile(vals,qt)
    print(f"empirical quantile {qt:.2f}: predicted P={1-math.exp(-lam(x)):.3f}  log10 lambda1={0.5*math.log10(x):.2f}")
print("log10 N/(d+1)=%.2f"%(math.log10(N)/(d+1)))
