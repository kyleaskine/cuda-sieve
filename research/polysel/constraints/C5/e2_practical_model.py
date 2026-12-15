#!/usr/bin/env python3
"""E2: practical-size Dickman model, t=2 (a-b*alpha) vs t=3 (a+b*alpha+c*alpha^2) vs t=3 thin slab.

For digits D of N, degree d, bound B, box H (|a|,|b|<=H; |c|<=C for t=3):
  m = N^(1/(d+1)); roots of f ~ 1 so
  t=2: alg = m * H^d,          rat = H*m
  t=3: alg = m^2 * H^d,        rat = max(H*m, C*m^2)   (a + b m + c m^2)
Work W = number of candidates = H^2 (t=2), H^2*C (t=3); relations needed R = 1.2*pi(B) (no large primes; same for both).
For each (D,d,B): solve H from  W * rho(ua)*rho(ur) = R, then minimise W over d, B (and C for the slab).
Output log10(W_min) per variant, and the ratio.
"""
import numpy as np, math, sys
from scipy.optimize import brentq

# --- Dickman rho on a grid ---
h = 1e-3
UMAX = 60.0
n = int(UMAX/h)+1
rho = np.zeros(n)
k1 = int(1/h)
rho[:k1+1] = 1.0
# u*rho'(u) = -rho(u-1)  -> use integral form with trapezoid: rho(u) = rho(u-1) ... use stepping
# d/du (u rho(u)) = rho(u) - rho(u-1)  => u rho(u) = (u-1)... integrate
F = np.zeros(n)  # F = u*rho(u)
u = np.arange(n)*h
F[:k1+1] = u[:k1+1]
for i in range(k1+1, n):
    # F(u_i) = F(u_{i-1}) + h/2 * [ (rho(u_{i-1})-rho(u_{i-1}-1)) + (rho(u_i)-rho(u_i-1)) ], rho(u_i) unknown: solve
    # F_i = F_{i-1} + h/2*(rho_{i-1}-rho_{i-1-k1}) + h/2*(F_i/u_i - rho_{i-k1})
    a = F[i-1] + 0.5*h*(rho[i-1]-rho[i-1-k1]) - 0.5*h*rho[i-k1]
    F[i] = a/(1-0.5*h/u[i])
    rho[i] = F[i]/u[i]
lnrho = np.log(np.maximum(rho, 1e-300))
def lrho(x):
    """ln rho(x); for x beyond the table use asymptotic -x ln x"""
    if x <= 1: return 0.0
    if x < UMAX:
        return float(np.interp(x, u, lnrho))
    return -x*(math.log(x)+math.log(math.log(x))-1)
assert abs(rho[int(2/h)] - 0.3068528) < 1e-4, rho[int(2/h)]
assert abs(rho[int(3/h)] - 0.0486083) < 1e-4

def pi_(B):
    return B/(np.log(B)-1.0)

def lrho_v(x):
    x = np.asarray(x, float)
    out = np.interp(x, u, lnrho)
    big = x >= UMAX
    out = np.where(big, -x*(np.log(np.maximum(x,2))+np.log(np.log(np.maximum(x,2)))-1), out)
    return np.where(x <= 1, 0.0, out)

LNB = np.linspace(np.log(1e5), np.log(3e12), 120)[:, None, None]
LNH = np.linspace(np.log(10), np.log(1e13), 500)[None, :, None]
def best(D, d, t, slabfracs=(1.0,)):
    """min ln W over (B,H,C) s.t. W*p >= 1.2 pi(B). C = H*frac (t=3), frac in slabfracs; returns (lnW, H, B, C)"""
    lnN = D*np.log(10); lnm = lnN/(d+1)
    res = (1e300,)
    for fr in slabfracs:
        lnC = LNH + np.log(fr)
        if t == 2:
            lnC = LNH*0 - 1e9
            ln_alg = lnm + d*LNH + 0*LNB; ln_rat = LNH + lnm + 0*LNB; lnW = 2*LNH + 0*LNB
        else:
            ln_alg = 2*lnm + d*LNH + 0*LNB
            ln_rat = np.maximum(LNH+lnm, lnC+2*lnm) + 0*LNB
            lnW = 2*LNH + lnC + 0*LNB
        val = lnW + lrho_v(ln_alg/LNB) + lrho_v(ln_rat/LNB) - np.log(1.2*pi_(np.exp(LNB)))
        ok = val >= 0
        if not ok.any(): continue
        lw = np.where(ok, lnW, np.inf)
        idx = np.unravel_index(np.argmin(lw), lw.shape)
        if lw[idx] < res[0]:
            res = (lw[idx], np.exp(LNH[0, idx[1], 0]), np.exp(LNB[idx[0], 0, 0]), fr)
    return res

if __name__ == '__main__':
    L10 = np.log(10)
    fr_list = [1.0, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4, 1e-5]
    print("D | t=2 best (d, log10W, H, B) | t=3 full cube C=H (d, log10W) | t=3 best slab C=frac*H (d, log10W, frac) | log10(W3full/W2)")
    for D in (60, 80, 100, 130, 160, 200, 250):
        r2 = min(((best(D, d, 2)[0]/L10, d, best(D, d, 2)) for d in range(2, 13)), key=lambda x: x[0])
        r3 = min(((best(D, d, 3)[0]/L10, d) for d in range(2, 15)), key=lambda x: x[0])
        r3s = min(((best(D, d, 3, fr_list)[0]/L10, d, best(D, d, 3, fr_list)[3]) for d in range(2, 15)), key=lambda x: x[0])
        print(f"{D:4d} | d={r2[1]} {r2[0]:.2f} H={r2[2][1]:.2e} B={r2[2][2]:.2e} | d={r3[1]} {r3[0]:.2f} | d={r3s[1]} {r3s[0]:.2f} frac={r3s[2]} | {r3[0]-r2[0]:+.2f}", flush=True)
