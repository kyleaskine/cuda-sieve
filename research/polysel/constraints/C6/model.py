# Finite-size heuristic cost model for NFS (k=1) and Coppersmith-style MNFS (rational side shared, k algebraic fields).
# ALL outputs are HEURISTIC model outputs. See notes.md for assumptions.
import numpy as np, math, itertools, sys
# Dickman rho table
H=0.002; UMAX=30.0
us=np.arange(0,UMAX+H,H); rho=np.ones_like(us)
# u rho'(u) = -rho(u-1) ; trapezoid with delay
n1=int(round(1/H))
for i in range(n1+1,len(us)):
    # rho(u_i)=rho(u_{i-1}) - H*0.5*(rho(u_{i-1}-1)/u_{i-1}+rho(u_i-1)/u_i)
    rho[i]=rho[i-1]-H*0.5*(rho[i-1-n1]/us[i-1]+rho[i-n1]/us[i])
from scipy.special import expi
from scipy.optimize import brentq
EG=0.5772156649015329
def _lnrho_sp(u):
    xi=brentq(lambda x: x+math.log1p(-1/(1+u*x))*0 - math.log(1+u*x), 1e-9, 1e4) if False else brentq(lambda x: x-math.log(1+u*x), 1e-6, 1e4)
    ein=expi(xi)-math.log(xi)-EG
    xip=xi/(math.exp(xi)-u)
    return EG-u*xi+ein+0.5*math.log(xip/(2*math.pi))
_gu=np.exp(np.linspace(math.log(6.0),math.log(20000.0),1500))
_gl=np.array([_lnrho_sp(u) for u in _gu])
lnrho_tab=np.log(np.maximum(rho,1e-300))
def lnR(u):
    u=np.asarray(u,dtype=float)
    uu=np.clip(u,0,6.0)
    tab=np.interp(uu,us,lnrho_tab)
    sp=np.interp(np.log(np.maximum(u,6.0)),np.log(_gu),_gl)
    return np.where(u<6.0,tab,sp)
def R(u): return np.exp(lnR(u))
def pi(x): return x/math.log(x)
class P: pass
def smooth(lnx,lnB,gam):
    return lnR(lnx/(lnB*gam))   # returns LOG probability
def design(D,d,k,Br,Ba,cf,gam,t,w,mode,fsurv=3.0,kfun='lat'):
    lnN=D*math.log(10); lnn=lnN/(d+1)
    W=max(1.0,(k/(d+1.0)))**(1.0/(d+1)) if kfun=='lat' else 1.0
    lnBr,lnBa=math.log(Br),math.log(Ba)
    Cc=pi(Br)+k*pi(Ba)
    lnN_=D*math.log(10); L1_=lnN_**(1/3)*math.log(lnN_)**(2/3); lnA=np.linspace(math.log(1e3),max(math.log(1e12),3.0*L1_),700)
    A=np.exp(lnA); S=2*A*A*0.61
    lG=math.log(0.5)+lnn+lnA
    lF=math.log(cf*W)+lnn+d*lnA+math.log(0.3)
    lpr=smooth(lG,lnBr,gam); lpa=smooth(lF,lnBa,gam); pr=np.exp(lpr); pa=np.exp(lpa)
    rel=S*pr*k*pa
    idx=np.nonzero(rel>=1.2*Cc)[0]
    if len(idx)==0: return None
    i=idx[0]
    if i>0:  # interpolate the crossing in log space
        y0,y1=math.log(rel[i-1]),math.log(rel[i]); tt=(math.log(1.2*Cc)-y0)/(y1-y0)
        lA=lnA[i-1]+tt*(lnA[i]-lnA[i-1]); Ai=math.exp(lA)
        S_=2*Ai*Ai*0.61
        lG_=math.log(0.5)+lnn+lA; lF_=math.log(cf*W)+lnn+d*lA+math.log(0.3)
        pr_=math.exp(smooth(lG_,lnBr,gam)); pa_=math.exp(smooth(lF_,lnBa,gam))
        S,pr,pa,nrel=S_,pr_,pa_,S_*pr_*k*pa_; A=np.array([Ai]); i=0
    else:
        S,pr,pa,nrel=S[i],pr[i],pa[i],rel[i]
    if mode=='full': cost_sieve=2*S+fsurv*nrel*t
    else: cost_sieve=S+S*pr*k*t
    cost_mat=w*Cc**2
    return dict(cost=cost_sieve+cost_mat,sieve=cost_sieve,mat=cost_mat,A=A[i] if len(A)>1 else A[0],S=S,Cc=Cc,pr=pr,pa=pa,Br=Br,Ba=Ba,d=d,k=k,W=W)
def best(D,k,cf,gam,t,w,mode,ds=None,fsurv=3.0,kfun='lat',nb=26):
    lnN=D*math.log(10); L1=lnN**(1/3)*math.log(lnN)**(2/3)
    if ds is None:
        d0=(lnN/math.log(lnN))**(1/3)*1.4
        ds=sorted(set([max(3,int(round(d0))+j) for j in (-1,0,1)]))
    bestr=None
    lbs=np.linspace(math.log(2e5),max(math.log(1e11),1.25*L1),nb)
    for d in ds:
        for lbr in lbs:
            for lba in (lbs if mode!='full' else [lbr]):
                r=design(D,d,k,math.exp(lbr),math.exp(lba),cf,gam,t,w,mode,fsurv,kfun)
                if r and (bestr is None or r['cost']<bestr['cost']): bestr=r
    if bestr is None: return None
    from scipy.optimize import minimize
    d=bestr['d']
    def f(x):
        r=design(D,d,k,math.exp(x[0]),math.exp(x[1]),cf,gam,t,w,mode,fsurv,kfun)
        return math.log(r['cost']) if r else 1e9
    x0=[math.log(bestr['Br']),math.log(bestr['Ba'])]
    if mode=='full':
        g=lambda y: f([y[0],y[0]])
        m=minimize(g,[x0[0]],method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-6}); x=[m.x[0],m.x[0]]
    else:
        m=minimize(f,x0,method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-6}); x=m.x
    r=design(D,d,k,math.exp(x[0]),math.exp(x[1]),cf,gam,t,w,mode,fsurv,kfun)
    return r if r and r['cost']<bestr['cost'] else bestr
if __name__=='__main__':
    cf=float(sys.argv[1]); gam=float(sys.argv[2]); t=float(sys.argv[3]); w=float(sys.argv[4])
    Ds=[int(x) for x in sys.argv[5].split(',')]; ks=[int(x) for x in sys.argv[6].split(',')]
    for D in Ds:
        base=best(D,1,cf,gam,t,w,'full')
        print(f'D={D} FULL k=1: cost={base["cost"]:.3e} d={base["d"]} B={base["Br"]:.2e} A={base["A"]:.2e} S={base["S"]:.2e} mat%={100*base["mat"]/base["cost"]:.0f}',flush=True)
        c1=None
        for k in ks:
            r=best(D,k,cf,gam,t,w,'copp')
            if r:
                if k==1: c1=r['cost']
                print(f'   k={k:5d} cost/full={r["cost"]/base["cost"]:.3f} cost/copp1={r["cost"]/c1:.3f} d={r["d"]} Br={r["Br"]:.2e} Ba={r["Ba"]:.2e} A={r["A"]:.1e} mat%={100*r["mat"]/r["cost"]:.0f} tests%={100*(r["sieve"]-r["S"])/r["cost"]:.0f}',flush=True)
