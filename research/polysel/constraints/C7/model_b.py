"""Line (b): asymmetric bounds. Toy cost model for GNFS at D digits, deg d, using Dickman rho.
Model (all heuristic, assumptions printed):
  size constraint  ln||f|| + d ln||g|| = ln N  (resultant bound with equality, deg g = 1);  theta = ln||g||/ln N
  region           half disk radius A (|a|,b<=r), r uniform in area, F ~ ||f|| r^d, G ~ ||g|| r
  u_F = (ln F + alpha_F)/ln B_F ,  u_G = (ln G + alpha_G)/ln B_G
  relations needed = pi(B_F)+pi(B_G); coprime pairs = 3A^2/pi ; sieve cost = pi A^2/2 points
  total cost T = sieve + kappa*(pi(B_F)+pi(B_G))^2  (matrix), kappa calibrated so that matrix/sieve = beta at the
  symmetric (B_F=B_G), base-m (theta=1/(d+1)) optimum.
"""
import sys
import numpy as np
from scipy.optimize import brentq, minimize
import dick

D = int(sys.argv[1]) if len(sys.argv) > 1 else 150
d = int(sys.argv[2]) if len(sys.argv) > 2 else 5
LN10 = np.log(10.0)
lnN = D * LN10
ALPHA_F, ALPHA_G = -5.0, 0.0   # assumed (natural log units)
tn, tw = np.polynomial.legendre.leggauss(300)
tn = (tn + 1) / 2; tw = tw / 2           # t = (r/A)^2 in (0,1), density uniform in area


_UG = np.linspace(0, 40, 4001)
_TAB = {}
def _ss(u, k, nlp):
    key = (k, nlp)
    if key not in _TAB:
        _TAB[key] = dick.semismooth(_UG, k, nlp, nv=60)
    return np.interp(np.clip(u, 0, 40), _UG, _TAB[key])


def pi_(B):
    return B / np.log(B)   # crude pi(B) ~ B/ln B


def Ybar(lnA, lnBF, lnBG, theta, k=None, nlp=0):
    lnr = lnA + 0.5 * np.log(tn)
    lnF = max(1.0 / (d + 1), 1 - d * theta) * lnN + d * lnr
    lnG = theta * lnN + lnr
    uF = np.maximum((lnF + ALPHA_F) / lnBF, 0)
    uG = np.maximum((lnG + ALPHA_G) / lnBG, 0)
    if nlp == 0:
        y = dick.rho(uF) * dick.rho(uG)
    else:
        kF, kG = k
        y = _ss(uF, kF, nlp) * _ss(uG, kG, nlp)
    return float(np.sum(tw * y))


def solve_A(lnBF, lnBG, theta, k=None, nlp=0, need_mult=1.0):
    P = (pi_(np.exp(lnBF)) + pi_(np.exp(lnBG))) * need_mult
    f = lambda lnA: np.log(3 / np.pi) + 2 * lnA + np.log(max(Ybar(lnA, lnBF, lnBG, theta, k, nlp), 1e-300)) - np.log(P)
    lo, hi = np.log(1e3), np.log(1e14)
    if f(hi) < 0:
        return None
    if f(lo) > 0:
        return lo
    return brentq(f, lo, hi, xtol=1e-6)


def cost(lnBF, lnBG, theta, kappa, k=None, nlp=0, need_mult=1.0):
    lnA = solve_A(lnBF, lnBG, theta, k, nlp, need_mult)
    if lnA is None:
        return 1e300, None
    S = 0.5 * np.pi * np.exp(2 * lnA)
    P = (pi_(np.exp(lnBF)) + pi_(np.exp(lnBG))) * need_mult
    return S + kappa * P * P, (S, kappa * P * P, lnA)


def opt(kappa, sym=False, theta_fixed=None, k=None, nlp=0, need_mult=1.0, x0=None):
    th0 = 1 / (d + 1)
    def fun(x):
        if sym:
            lnBF = lnBG = x[0]; th = x[1] if theta_fixed is None else theta_fixed
        else:
            lnBF, lnBG = x[0], x[1]; th = x[2] if theta_fixed is None else theta_fixed
        if th < 0.005 or th > 1 / d - 0.005:
            return 1e300
        return np.log(cost(lnBF, lnBG, th, kappa, k, nlp, need_mult)[0])
    if x0 is None:
        x0 = [np.log(1e7)] + ([] if sym else [np.log(1e7)]) + ([th0] if theta_fixed is None else [])
    best = None
    for trial in range(2):
        r = minimize(fun, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=800))
        if best is None or r.fun < best.fun:
            best = r
        x0 = list(r.x)
    x = best.x
    if sym:
        lnBF = lnBG = x[0]; th = x[1] if theta_fixed is None else theta_fixed
    else:
        lnBF, lnBG = x[0], x[1]; th = x[2] if theta_fixed is None else theta_fixed
    T, parts = cost(lnBF, lnBG, th, kappa, k, nlp, need_mult)
    return dict(T=T, S=parts[0], M=parts[1], BF=np.exp(lnBF), BG=np.exp(lnBG), theta=th, A=np.exp(parts[2]))


def describe(tag, r):
    lnA = np.log(r['A'])
    lnF = max(1.0 / (d + 1), 1 - d * r['theta']) * lnN + d * lnA
    lnG = r['theta'] * lnN + lnA
    print(f"{tag:34s} T={r['T']:.3e} sieve={r['S']:.3e} mat/sieve={r['M']/r['S']:.3f} "
          f"BF=1e{np.log10(r['BF']):.2f} BG=1e{np.log10(r['BG']):.2f} theta={r['theta']:.4f} (base-m {1/(d+1):.4f}) "
          f"A=1e{np.log10(r['A']):.2f} uF(edge)={(lnF+ALPHA_F)/np.log(r['BF']):.2f} uG(edge)={(lnG+ALPHA_G)/np.log(r['BG']):.2f}")


if __name__ == "__main__":
    print(f"D={D} digits d={d} alpha_F={ALPHA_F} alpha_G={ALPHA_G}")
    for beta in [0.03, 0.1, 0.3]:
        # calibrate kappa at sym, theta fixed base-m
        kap = 0.0
        for it in range(6):
            r = opt(kap, sym=True, theta_fixed=1 / (d + 1))
            ratio = r['M'] / r['S'] if kap > 0 else 0
            kap = (beta * r['S'] / ((2 * pi_(r['BF'])) ** 2)) if kap == 0 else kap * (beta / max(ratio, 1e-9))
        print(f"--- beta={beta} kappa={kap:.3e}")
        r0 = opt(kap, sym=True, theta_fixed=1 / (d + 1)); describe("sym B, base-m theta", r0)
        r1 = opt(kap, sym=True); describe("sym B, theta free", r1)
        r2 = opt(kap, sym=False, theta_fixed=1 / (d + 1)); describe("asym B, base-m theta", r2)
        r3 = opt(kap, sym=False); describe("asym B, theta free", r3)
        print(f"  gain asym/sym at base-m theta: {r0['T']/r2['T']:.3f}; theta free sym {r0['T']/r1['T']:.3f}; asym+theta {r0['T']/r3['T']:.3f}")
