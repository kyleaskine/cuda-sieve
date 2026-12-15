"""C8 (b): amortisation.  m jobs share one search.  Per-job cost C_m(n) = c*n/m + E[S(M_n)].  Uses sim_alloc families (exp-tail, pareto).
Baseline: c set so that for m=1 the optimum is n*=n_w (today's budget optimal), gamma=1.
Break-even: a shared polynomial that is worse by a factor (1-delta) in E (less specialised) still pays when C_m(delta) <= C_1."""
import numpy as np
from scipy.optimize import brentq
import sim_alloc as A

for fam in ("exp-tail","pareto"):
    par=A.calibrate(fam); Q=A.make_family(fam,par); g=1.0
    Mref=Q(A.qtail(A.NW)).mean(); h=0.02
    Sa=((Q(A.qtail(A.NW*np.exp(-h)))/Mref)**(-g)).mean(); Sb=((Q(A.qtail(A.NW*np.exp(h)))/Mref)**(-g)).mean()
    c0=-(Sb-Sa)/(A.NW*(np.exp(h)-np.exp(-h)))
    grid=np.exp(np.linspace(np.log(A.NW/30),np.log(A.NW*3e5),700))
    Smat=np.array([((Q(A.qtail(n))/Mref)**(-g)).mean() for n in grid])
    def best(m,delta=0.0):
        C=c0*grid/m+Smat*(1-delta)**(-g)
        i=C.argmin(); return C[i],grid[i],Smat[i]*(1-delta)**(-g)
    C1=best(1)[0]
    print('==',fam,'gamma=1, baseline f*(m=1)=%.4f'%(c0*A.NW/Smat[np.argmin(abs(grid-A.NW))]))
    print(' m   n*/n_w   search/one-job-sieve   per-job search share   C_m/C_1   (power-law prediction m^(-b/(1+b)), b=0.054: )')
    for m in (1,3,10,30,100,1000,10000):
        C,n,S=best(m)
        print(' %-6d %-9.3g %-20.3f %-20.4f %-9.3f %.3f'%(m,n/A.NW,c0*n/S,c0*n/m/S,C/C1,m**(-0.054/1.054)))
    print(' break-even m for a shared polynomial that is worse by delta in E (per-N tuned alternative costs C_1):')
    for d in (0.02,0.05,0.10,0.20):
        ms=[m for m in np.unique(np.round(np.geomspace(1,1e7,400)))]
        ok=[m for m in ms if best(m,d)[0]<=C1]
        print('   delta=%.0f%%: m* = %s   (formula (1+delta)^((1+b)/eps) with eps=0.052: %.1f)'%(100*d,'%g'%ok[0] if ok else '>1e7',(1+d)**(1.054/0.052)))
