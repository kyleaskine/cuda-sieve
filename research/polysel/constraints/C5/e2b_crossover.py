#!/usr/bin/env python3
"""E2b: how small must the per-dimension norm multiplier mu (ln mu = x*ln m) be for t=3 to beat t=2?
t=2 uses the true m=N^(1/(d+1)). t=3 uses alg = mu^2 H^d, rat = max(H mu, C mu^2) with mu = m^x."""
import numpy as np
from e2_practical_model import *
L10=np.log(10)
def best3(D,d,x):
    lnN=D*np.log(10); lnmu=x*lnN/(d+1)
    ln_alg=2*lnmu+d*LNH+0*LNB; ln_rat=np.maximum(LNH+lnmu,LNH+2*lnmu)+0*LNB
    lnW=3*LNH+0*LNB
    val=lnW+lrho_v(ln_alg/LNB)+lrho_v(ln_rat/LNB)-np.log(1.2*pi_(np.exp(LNB)))
    ok=val>=0
    return np.min(np.where(ok,lnW,np.inf)) if ok.any() else np.inf
for D in (60,100,160):
    w2=min(best(D,d,2)[0] for d in range(2,13))
    print(f"D={D}: t=2 log10W={w2/L10:.2f}")
    for x in (1.0,0.75,0.5,0.35,0.25,0.15,0.1,0.05,0.0):
        w3=min(best3(D,d,x) for d in range(2,15))
        print(f"   mu=m^{x:4.2f}: t=3 log10W={w3/L10:.2f}  diff={ (w3-w2)/L10:+.2f}")
