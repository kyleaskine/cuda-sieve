#!/usr/bin/env python3
"""E1: asymptotic L_N[1/3,c] constant for t-parameter relations (t=2 is the usual a-b*alpha).

Model (heuristic, same as the textbook derivation of (64/9)^(1/3)):
  deg f = d = delta*(ln N/ln ln N)^(1/3), ||f|| ~ m ~ N^(1/(d+1)) (base-m, forced by resultant bound),
  box H^t, H = L[1/3,eta], B = L[1/3,beta],
  algebraic norm  ~ m^(t-1) H^d     (Res(f,h), deg h = t-1)
  rational norm   ~ m^(t-1) H       (a+b m+...+z m^(t-1))
  need  H^t * rho(u) >= B,  u = ln(norm product)/ln B ; sieve cost H^t, linear algebra B^2, balance t*eta = 2*beta.
In units of (ln N)^(2/3) (ln ln N)^(1/3):
  ln(1/rho) = u ln u ~ (1/3) * [ (delta*eta + 2(t-1)/delta) / beta ]  (times (lnN)^(2/3)(lnlnN)^(1/3))
  => t*eta = beta + (delta*eta + 2(t-1)/delta)/(3 beta)
With t*eta = 2 beta:  3 beta^2 = delta*eta + 2(t-1)/delta,  eta = 2 beta/t.
cost exponent c = 2*beta (minimise over delta).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

def beta_of(delta, t):
    # beta^2 - (2 delta/(3t)) beta - 2(t-1)/(3 delta) = 0, positive root
    a = 1.0; b = -2*delta/(3*t); c = -2*(t-1)/(3*delta)
    return (-b + np.sqrt(b*b - 4*a*c))/(2*a)

for t in (2, 3, 4, 5):
    r = minimize_scalar(lambda dl: 2*beta_of(dl, t), bounds=(0.05, 20), method='bounded')
    print(f"t={t}: best delta={r.x:.4f}  c={r.fun:.4f}   (t=2 reference (64/9)^(1/3)={(64/9)**(1/3):.4f})")
