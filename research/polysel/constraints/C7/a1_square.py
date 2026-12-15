"""Attempt A1: make the rational side a perfect square (times small k) by construction: a = b*m - k*c^2, so G=-k c^2.
Then only F needs to be smooth. Candidate index t = b*k (number of candidates with b*k<=T is ~T ln T; we use T).
|a| ~ sqrt(k b m) -> F ~ ||f|| * (k b m)^(d/2), ||f|| ~ N^(1/(d+1)), m ~ N^(1/(d+1)).  Heuristic; ignores alpha.
Cost = number of candidates T that must be tested to see Pi=2 pi(B) smooth F values; compare with sieve points of model_b."""
import sys, numpy as np
import dick
D=int(sys.argv[1]); d=int(sys.argv[2])
lnN=D*np.log(10.0); lnm=lnN/(d+1)
def lnF(t): return lnm + (d/2.0)*(np.log(t)+lnm)
ts=np.exp(np.linspace(0,60,6001))   # t from 1 to e^60
best=None
for lnB in np.log(10)*np.arange(6,14.01,0.5):
    B=np.exp(lnB); Pi=2*B/lnB
    u=lnF(ts)/lnB
    p=dick.rho(u)
    # cumulative expected relations R(T)=int p dt
    R=np.concatenate([[0],np.cumsum(0.5*(p[1:]+p[:-1])*np.diff(ts))])
    idx=np.searchsorted(R,Pi)
    T=ts[idx] if idx<len(ts) else np.inf
    print(f"B=1e{lnB/np.log(10):.1f}  Pi={Pi:.2e}  T_needed={T:.3e}  u at T={u[min(idx,len(u)-1)]:.1f}")
    if best is None or T<best[0]: best=(T,lnB/np.log(10))
print("best",best)
