#!/usr/bin/env python3
"""Dickman-rho cost model for NFS polynomial-pair families (my own, simple, heuristic).

pair = (d1, d2, e1, e2): deg f, deg g, and the coefficient-size exponents (||f|| ~ N^e1, ||g|| ~ N^e2).
Region: |a| <= S, 1 <= b <= S (skew 1), t = max(|a|,b)/S has P(t' <= t) = t^2.
Typical norm  |F| ~ kappa * N^e1 * (t S)^d1,  |G| ~ kappa * N^e2 * (t S)^d2.
P(a,b relation) = rho(u_F) rho(u_G),  u = (ln|H| / ln B) - lp_shift   (lp_shift models large primes crudely).
Need R = 2 pi(B) relations (both factor bases).  Cost = area + w * R^2  (sieve ~ points, LA ~ R^2), minimised over B.
Only RELATIVE costs between pair types matter; the same kappa, w, lp_shift are used for all pairs.
"""
import numpy as np, math, sys

# ---- Dickman rho on a grid
H = 1e-3
UMAX = 140.0
_u = np.arange(0, UMAX + H, H)
_rho = np.ones_like(_u)
_lag = int(round(1 / H))
for i in range(_lag + 1, len(_u)):
    # rho'(u) = -rho(u-1)/u ; trapezoid on the delay equation
    _rho[i] = _rho[i - 1] - H * 0.5 * (_rho[i - 1 - _lag] / _u[i - 1] + _rho[i - _lag] / _u[i])
_rho = np.maximum(_rho, 1e-300)
_lrho = np.log(_rho)


def lrho(u):
    u = np.asarray(u, dtype=float)
    out = np.interp(np.clip(u, 0, UMAX), _u, _lrho)
    return np.where(u > UMAX, -1e9, out)


def pi_(x):
    return x / (math.log(x) - 1.08)


_tq = (np.arange(200) + 0.5) / 200
_wq = 2 * _tq / 200  # density 2t


def log_yield(lnN, pair, lnS, lnB, kappa=0.3, lp=0.0):
    d1, d2, e1, e2 = pair
    ly = 0.0
    # integrate over t with weights 2t dt
    lnt = np.log(_tq)
    lF = math.log(kappa) + e1 * lnN + d1 * (lnS + lnt)
    lG = math.log(kappa) + e2 * lnN + d2 * (lnS + lnt)
    uF = np.maximum(lF / lnB - lp, 0.0)
    uG = np.maximum(lG / lnB - lp, 0.0)
    val = np.sum(_wq * np.exp(lrho(uF) + lrho(uG)))
    return math.log(max(val, 1e-300))


def best_cost(digits, pair, kappa=0.3, lp=0.0, w=0.1, want_params=False):
    lnN = digits * math.log(10)
    best = None
    for lnB in np.linspace(math.log(2e4), math.log(1e13), 80):
        B = math.exp(lnB)
        R = 2 * pi_(B)
        # smallest S with area*yield >= R (area*yield is NOT monotone in S, so scan upward)
        lnS = None
        for mid in np.arange(3.0, 70.0, 0.1):
            lg = math.log(12 / math.pi ** 2) + 2 * mid + log_yield(lnN, pair, mid, lnB, kappa, lp)
            if lg >= math.log(R):
                lnS = mid
                break
        if lnS is None:
            continue
        area = 12 / math.pi ** 2 * math.exp(2 * lnS)
        cost = area + w * R * R
        if best is None or cost < best[0]:
            best = (cost, B, lnS, area, R)
    if best is None:
        return (1e300, 1.0, 0.0, 1e300, 1.0)
    if want_params:
        return best
    return best[0]


def families():
    """name -> (pair, kind) ; kind 'C' = constructible for general N without knowing its factors,
    'H' = hypothetical/open, 'X' = needs a root of a tiny polynomial mod N (= needs the factorisation of N)"""
    fam = {}
    for d in range(3, 9):
        e = 1.0 / (d + 1)
        fam["(%d,1) base-m" % d] = ((d, 1, e, e), "C")
    for d in range(2, 8):   # Joux-Lercier-type: tiny f (deg d) with a root mod N, g = shortest vector of rank-d lattice
        fam["(%d,%d) tiny-f JL-type" % (d, d - 1)] = ((d, d - 1, 0.0, 1.0 / d), "X")
    for d in range(2, 7):   # tiny f of degree d, g of degree d: second minimum of the rank-(d+1) lattice containing f
        fam["(%d,%d) tiny-f" % (d, d)] = ((d, d, 0.0, 1.0 / d), "X")
    fam["(2,2) Montgomery tight"] = ((2, 2, 0.25, 0.25), "C")
    fam["(3,3) Coxon 5/24"] = ((3, 3, 5 / 24, 5 / 24), "C")
    fam["(3,3) hypoth. tight 1/6"] = ((3, 3, 1 / 6, 1 / 6), "H")
    fam["(3,2) hypoth. tight 1/5"] = ((3, 2, 1 / 5, 1 / 5), "H")
    fam["(4,4) hypoth. tight 1/8"] = ((4, 4, 1 / 8, 1 / 8), "H")
    fam["(5,5) hypoth. tight 1/10"] = ((5, 5, 1 / 10, 1 / 10), "H")
    return fam


def main():
    kappa = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
    lp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    digs = [int(t) for t in sys.argv[4].split(",")] if len(sys.argv) > 4 else [60, 80, 100, 120, 140, 160, 180, 200, 250]
    print("kappa=%g lp_shift=%g w=%g ; cost = sieve area + w*R^2 ; ratio is vs the best (d,1) base-m at that size" % (kappa, lp, w))
    for digits in digs:
        res = []
        for name, (pr, kind) in families().items():
            c, B, lnS, area, R = best_cost(digits, pr, kappa, lp, w, True)
            res.append((c, name, kind, B, lnS))
        res.sort()
        base = min(r for r in res if "base-m" in r[1])
        print("--- N = 10^%d : best base-m = %s (log10 cost %.2f)" % (digits, base[1], math.log10(base[0])))
        for c, name, kind, B, lnS in res[:9]:
            print("  %-26s %s log10cost=%6.2f ratio=%6.2f  B=1e%.1f S=1e%.1f" % (name, kind, math.log10(c), c / base[0], math.log10(B), lnS / math.log(10)))
        print("  best constructible non-base-m: ", [(n, round(c / base[0], 2)) for c, n, k, B, l in res if k == "C" and "base-m" not in n][:3])


if __name__ == "__main__":
    main()
