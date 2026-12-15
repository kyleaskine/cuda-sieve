# Heuristic model: "GNFS factory": ONE fixed small-coefficient f (size cfix, degree d) shared by many N; per-N linear g_N=p x - m' with p,m' ~ sqrt(N)
# (lattice-reduced from the root m of f mod N). Precompute: list of (a,b) with F(a,b) smooth over Bf (cost S sieve points, amortised over M numbers).
# Per N: test G_N(a,b) over the list (cost t per element) + matrix. Compare with the same model's ordinary NFS (both-sides sieve, g of size N^{1/(d+1)}).
import math, numpy as np, sys
import model
from scipy.optimize import minimize
def per_n(D,d,lnBf,lnBg,cfix,gam,t,w,M):
    lnN=D*math.log(10)
    Bf,Bg=math.exp(lnBf),math.exp(lnBg)
    C=Bf/lnBf+Bg/lnBg
    lnA=np.linspace(math.log(1e3),max(math.log(1e12),3*lnN**(1/3)*math.log(lnN)**(2/3)),700)
    A=np.exp(lnA); S=2*A*A*0.61
    lG=math.log(0.5)+0.5*lnN+lnA          # |p a - m' b| with p,m'~sqrt(N)
    lF=math.log(cfix*0.3)+d*lnA
    pf=np.exp(model.smooth(lF,lnBf,gam)); pg=np.exp(model.smooth(lG,lnBg,gam))
    rel=S*pf*pg
    idx=np.nonzero(rel>=1.2*C)[0]
    if len(idx)==0: return None
    i=idx[0]
    lst=S[i]*pf[i]
    return dict(per=lst*t+w*C**2, pre=S[i], total=S[i]/M+lst*t+w*C**2, S=S[i], lst=lst, C=C, A=A[i])
def best(D,cfix,gam,t,w,M):
    bestr=None
    for d in range(2,13):
        for lbf in np.linspace(math.log(1e5),math.log(1e11),16):
            for lbg in np.linspace(math.log(1e5),math.log(1e11),16):
                r=per_n(D,d,lbf,lbg,cfix,gam,t,w,M)
                if r and (bestr is None or r['total']<bestr['total']): bestr=dict(r,d=d,Bf=math.exp(lbf),Bg=math.exp(lbg))
    return bestr
if __name__=='__main__':
    cfix,gam,t,w=[float(x) for x in sys.argv[1:5]]
    for D in (100,120,150,200):
        base=model.best(D,1,0.1,gam,t,w,'full')
        out=[]
        for M in (1,1e3,1e9):
            r=best(D,cfix,gam,t,w,M)
            out.append(f"M={M:g}: total/N={r['total']/base['cost']:.2f}x (d={r['d']},pre={r['pre']:.1e},list={r['lst']:.1e})")
        print(f"D={D} std cost={base['cost']:.2e}; factory/std "," | ".join(out),flush=True)
