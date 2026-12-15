# (1) cross-check best_f against full-lattice enumeration; (2) count test: lambda1 distribution vs volume prediction
import sys, time, random
sys.path.insert(0,'.')
from lib import *
import numpy as np
d=int(sys.argv[1]); digits=int(sys.argv[2]); ns=int(sys.argv[3])
N,p,q=genN(int(digits*3.3219/2),99+d)
rng=random.Random(11)
Mf=np.array(gram_float(d,1.0)); detM=np.linalg.det(Mf)
n=d+1
Vn=math.pi**(n/2)/math.gamma(n/2+1)
G0=iroot(N,d+1)
vals=[]; cs=[]
t=time.time(); bad=0
for k in range(ns):
    while True:
        a=rng.randrange(1,2*G0); b=rng.randrange(1,2*G0)
        if gcd(a,b)==1 and gcd(b,N)==1: break
    ph,f,c=best_f(a,b,N,d,1,1,cmax=int(sys.argv[4]) if len(sys.argv)>4 else 6)
    vals.append(ph); cs.append(c)
    if k < 15:   # cross-check against full enumeration over L (all vectors with norm <= 3*best), filtered for f(a,b)!=0, f_d!=0
        rows=lattice_basis(a,b,N,d)
        Mi=gram_int(d,1,1); Lc=Mi[0][0]*(2*d+1)//4
        out,_=svp_exact(rows,d,1,1,mult=1)
        # need all vectors up to bound = phi(best_f)*Lc (re-run with proper bound)
        G=[[phi_bil(r1,r2,Mi) for r2 in rows] for r1 in rows]
        Gm=pari.matrix(n,n,[G[i][j] for i in range(n) for j in range(n)])
        T=pari.qflllgram(Gm)
        nr=[[sum(int(T[i,kk])*rows[i][cc] for i in range(n)) for cc in range(n)] for kk in range(n)]
        G2=[[phi_bil(r1,r2,Mi) for r2 in nr] for r1 in nr]
        try:
            sols=fincke_pohst(G2, int(ph*Lc*1.000001)+1)
        except RuntimeError:
            print('crosscheck skipped (too many reducible vectors)',a,b); continue
        bestfull=None
        for x in sols:
            v=[sum(x[i]*nr[i][cc] for i in range(n)) for cc in range(n)]
            if sum(v[i]*a**i*b**(d-i) for i in range(d+1))==0 or v[d]==0: continue
            pv=phi(v,Mi)/Lc
            if bestfull is None or pv<bestfull: bestfull=pv
        if bestfull is None or abs(bestfull-ph)>1e-6*ph: bad+=1; print("MISMATCH",a,b,ph,bestfull)
print("cross-check mismatches:",bad,"of",min(15,ns))
vals=np.array(vals)
print("samples",ns,"time %.1f"%(time.time()-t), "c distribution",{c:cs.count(c) for c in sorted(set(cs))})
lam=lambda x: Vn*x**(n/2)/(2*math.sqrt(detM)*N)
for qt in (0.02,0.05,0.1,0.25,0.5,0.75,0.9):
    x=np.quantile(vals,qt)
    print(f"empirical quantile {qt:.2f}: predicted P=1-exp(-lam)={1-math.exp(-lam(x)):.3f}   log10 lambda1={0.5*math.log10(x):.2f}")
print("log10 N/(d+1)=",math.log10(N)/(d+1), " Gaussian-heuristic log10 lambda1 =", (math.log10((math.gamma(n/2+1)*2*math.sqrt(detM)*N)**(1/n))-0.5*math.log10(math.pi)))
