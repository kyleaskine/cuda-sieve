#!/usr/bin/env python3
"""T4 library (own code, independent of C5 and D4 code).
Dickman rho, large-prime smoothness probabilities, alpha, polynomial parsing, and the polar 'ray' machinery for star-shaped
regions in the (a,b) plane (a signed, b >= 1).

Coordinates. Skewed polar: a = sq*x, b = y/sq with sq = sqrt(skew); x = r*tanh(phi), y = r*sech(phi), phi in (-Phi, Phi).
Then a/b = skew*sinh(phi), area element dx dy = r dr dtheta with dtheta = dphi/cosh(phi). Area is the same in (a,b) and (x,y).
Along a ray, F(a,b) = r^d * F(a1,b1) and G(a,b) = r * G(a1,b1) (homogeneous), so ln D(r) is known in closed form per ray.
"""
import math
import re
import numpy as np

# ----------------------------------------------------------------------------- Dickman rho
H = 0.002
UMAX = 40.0
_n = int(UMAX / H) + 1
_u = np.arange(_n) * H
_k1 = int(round(1 / H))


def _build_rho():
    # u rho'(u) = -rho(u-1)  <=>  d/du (u rho) = rho(u) - rho(u-1); trapezoid, implicit in rho(u_i)
    rho = np.zeros(_n)
    rho[:_k1 + 1] = 1.0
    Fv = np.zeros(_n)
    Fv[:_k1 + 1] = _u[:_k1 + 1]
    for i in range(_k1 + 1, _n):
        rhs = Fv[i - 1] + 0.5 * H * (rho[i - 1] - rho[i - 1 - _k1]) - 0.5 * H * rho[i - _k1]
        Fv[i] = rhs / (1 - 0.5 * H / _u[i])
        rho[i] = Fv[i] / _u[i]
    return rho


RHO = _build_rho()
assert abs(RHO[int(2 / H)] - 0.30685282) < 2e-5, RHO[int(2 / H)]
assert abs(RHO[int(3 / H)] - 0.04860839) < 2e-5
assert abs(RHO[int(5 / H)] - 3.5472e-4) < 2e-7


def rho(x):
    x = np.asarray(x, dtype=float)
    out = np.interp(x, _u, RHO, left=0.0)
    out = np.where(x < 0, 0.0, out)
    out = np.where(x > UMAX, 0.0, out)
    return out


_lnrho_tab = np.log(np.maximum(RHO, 1e-300))


def lnrho(x):
    """ln rho(x), x>=0; 0 for x<=1; asymptotic -x(ln x + ln ln x - 1) beyond the table."""
    x = np.asarray(x, dtype=float)
    xs = np.maximum(x, 1.0)
    inside = np.interp(np.minimum(xs, UMAX), _u, _lnrho_tab)
    xl = np.maximum(xs, 2.0)
    asym = -xl * (np.log(xl) + np.log(np.log(xl)) - 1.0)
    # continue the table smoothly: shift asymptotic so that it matches at UMAX
    off = float(np.interp(UMAX, _u, _lnrho_tab)) - (-UMAX * (math.log(UMAX) + math.log(math.log(UMAX)) - 1.0))
    return np.where(xs <= UMAX, inside, asym + off)


class LPTable:
    """P(u) = prob that a number of log-size u*lnB is lnB-smooth up to 'nlp' large primes in (B, 2^lpb], cofactor <= 2^mfb.
    nlp = 0: rho(u). nlp = 1: rho(u) + int_1^T rho(u-t)/t dt. nlp = 2 adds (1/2) int int_{t1+t2<=Tm} rho(u-t1-t2)/(t1 t2)."""

    def __init__(self, lnB, lpb, mfb, nlp):
        self.T = lpb * math.log(2) / lnB
        self.Tm = mfb * math.log(2) / lnB
        ug = np.arange(0, 60.0 + 1e-9, 0.01)
        P = rho(ug)
        if nlp >= 1 and self.T > 1:
            hh = (self.T - 1) / 40.0
            tt = 1 + (np.arange(40) + 0.5) * hh
            for t in tt:
                if t <= self.Tm:
                    P = P + hh * rho(ug - t) / t
        if nlp >= 2 and self.T > 1:
            hh = (self.T - 1) / 24.0
            tt = 1 + (np.arange(24) + 0.5) * hh
            for t1 in tt:
                for t2 in tt:
                    if t1 + t2 <= self.Tm:
                        P = P + 0.5 * hh * hh * rho(ug - t1 - t2) / (t1 * t2)
        self.ug = ug
        self.lnP = np.log(np.maximum(np.minimum(P, 1.0), 1e-300))
        self.P_raw = P

    def lnp(self, u):
        u = np.asarray(u, dtype=float)
        uc = np.minimum(np.maximum(u, 0.0), 60.0)
        v = np.interp(uc, self.ug, self.lnP)
        # beyond 60: extrapolate with slope of last 2 units
        s = (self.lnP[-1] - self.lnP[-201]) / (self.ug[-1] - self.ug[-201])
        return np.where(u > 60.0, v + s * (u - 60.0), v)


# ----------------------------------------------------------------------------- polynomial and alpha
def parse_poly(path):
    d = {}
    for line in open(path):
        m = re.match(r'\s*(c\d+|Y0|Y1|skew|n)\s*:\s*(\S+)', line)
        if m:
            d[m.group(1)] = m.group(2)
    deg = max(int(k[1:]) for k in d if re.match(r'c\d+$', k))
    c = [int(d['c%d' % i]) for i in range(deg + 1)]
    return dict(c=c, Y0=int(d['Y0']), Y1=int(d['Y1']), skew=float(d['skew']), n=int(d['n']), deg=deg)


def _primes(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


def _count_pk(c, p, k):
    """number of points (a:b) of P^1(Z/p^k) with F(a,b) = 0 mod p^k; returns (affine, projective)."""
    q = p ** k
    cm = [ci % q for ci in c]
    xs = np.arange(q, dtype=np.int64)
    v = np.zeros(q, dtype=np.int64)
    for ci in reversed(cm):
        v = (v * xs + ci) % q
    aff = int((v == 0).sum())
    # points (1:y), y = 0 mod p : F(1,y) = sum c_i y^(d-i)  (a=1) => coefficients reversed
    ys = np.arange(0, q, p, dtype=np.int64)
    w = np.zeros(len(ys), dtype=np.int64)
    for ci in cm:                       # Horner on reversed order: F(1,y)=c0 y^d + c1 y^(d-1)+... ; hmm: F(a,b)=sum c_i a^i b^(d-i)
        w = (w * ys + ci) % q          # => sum c_i y^(d-i) with c_0 highest power of y
    proj = int((w == 0).sum())
    return aff, proj


def alpha_poly(coef_low_to_high, pmax=2000, kmaxq=200000):
    """Murphy alpha (natural log units) with the exact average valuation e_p = sum_k N_k/(p^(k-1)(p+1)) (N_k = zeros of F in
    P^1(Z/p^k)); alpha = sum_p ln p (1/(p-1) - e_p). Prime powers p^k <= kmaxq are enumerated; for p^2 > kmaxq only k = 1.
    Returns (alpha, alpha_projective_part) where the second is the part of the sum from the projective points."""
    c = coef_low_to_high
    tot = 0.0
    totp = 0.0
    for p in _primes(pmax):
        p = int(p)
        e = 0.0
        ep = 0.0
        k = 1
        while True:
            if p ** k > kmaxq:
                break
            aff, proj = _count_pk(c, p, k)
            den = p ** (k - 1) * (p + 1.0)
            e += (aff + proj) / den
            ep += proj / den
            if aff + proj == 0:
                break
            k += 1
        tot += math.log(p) * (1.0 / (p - 1) - e)
        totp += math.log(p) * (-ep)
    return tot, totp


# ----------------------------------------------------------------------------- rays
class Rays:
    """Rays in skewed polar coordinates for a polynomial pair F (list c0..cd), G(a,b) = Y1*a + Y0*b (or a custom function)."""

    def __init__(self, c, skew, norms=None, dphi=0.004, amax_over_b=1e11, Gfun=None):
        self.c = [float(x) for x in c]
        self.d = len(c) - 1
        self.skew = skew
        sq = math.sqrt(skew)
        Phi = math.asinh(amax_over_b / skew)
        n = int(Phi / dphi)
        self.phi = (np.arange(-n, n) + 0.5) * dphi
        self.dphi = dphi
        ph = self.phi
        self.th_w = dphi / np.cosh(ph)                # dtheta
        x1, y1 = np.tanh(ph), 1.0 / np.cosh(ph)       # unit ray in skewed coords
        self.a1 = sq * x1
        self.b1 = y1 / sq
        self.rmin = sq * np.cosh(ph)                   # b >= 1
        d = self.d
        F1 = sum(ci * self.a1 ** i * self.b1 ** (d - i) for i, ci in enumerate(self.c))
        self.lF1 = np.log(np.abs(F1) + 1e-300)
        if Gfun is None:
            raise ValueError('Gfun needed')
        self.lG1 = np.log(np.abs(Gfun(self.a1, self.b1)) + 1e-300)
        self.sq = sq

    def lnD_ray(self, lnr, model, idx=slice(None)):
        """ln D at radius exp(lnr) on rays idx (broadcast)."""
        lF = self.lF1[idx] + self.d * lnr
        lG = self.lG1[idx] + lnr
        return model.lnD(lF, lG)

    # region integral of D over {rmin <= r <= rad(phi)}; returns (area, integral)
    def region(self, rad, model, nq=160):
        rad = np.maximum(rad, self.rmin)
        area = float(np.sum(0.5 * (rad ** 2 - self.rmin ** 2) * self.th_w))
        act = np.nonzero(rad > self.rmin * (1 + 1e-9))[0]
        lo_all = np.log(self.rmin)
        hi_all = np.log(rad)
        tot = 0.0
        nq = nq + (nq % 2)
        w = np.ones(nq + 1)
        w[1:-1:2] = 4
        w[2:-1:2] = 2
        t = np.linspace(0, 1, nq + 1)
        ch = 4000
        for s in range(0, len(act), ch):
            ix = act[s:s + ch]
            lo, hi = lo_all[ix], hi_all[ix]
            l = lo[:, None] + (hi - lo)[:, None] * t[None, :]
            lF = self.lF1[ix][:, None] + self.d * l
            lG = self.lG1[ix][:, None] + l
            f = np.exp(model.lnD(lF, lG) + 2 * l)
            hstep = (hi - lo) / nq
            tot += float(np.sum(self.th_w[ix] * hstep * (f @ w) / 3.0))
        return area, tot

    def level_radius(self, lam_ln, model, lnrmax=60.0):
        """radius where ln D = lam_ln on every ray (D decreasing in r): bisection in ln r."""
        lo = np.log(self.rmin).copy()
        hi = np.full_like(lo, lnrmax)
        d0 = self.lnD_ray(lo, model, slice(None))
        empty = d0 < lam_ln
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ok = self.lnD_ray(mid, model, slice(None)) >= lam_ln
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        rad = np.exp(0.5 * (lo + hi))
        return np.where(empty, self.rmin, rad)

    def level_set(self, S, model):
        """superlevel set {D >= lambda, b >= 1} of area S: returns (rad, area, integral)."""
        lo, hi = -400.0, 0.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            rad = self.level_radius(mid, model)
            a = float(np.sum(0.5 * (np.maximum(rad, self.rmin) ** 2 - self.rmin ** 2) * self.th_w))
            if a > S:
                lo = mid
            else:
                hi = mid
        rad = self.level_radius(0.5 * (lo + hi), model)
        A, I = self.region(rad, model)
        return rad, A, I, 0.5 * (lo + hi)

    def rect_rad(self, X, Y):
        """|x|<=X, 0<y<=Y in skewed coords (|a|<=X*sq, b<=Y*sq... i.e. b<=Y/ (1/sq))."""
        x1 = np.abs(np.tanh(self.phi))
        y1 = 1.0 / np.cosh(self.phi)
        return np.minimum(X / np.maximum(x1, 1e-300), Y / y1)

    def best_rect(self, S, model, kcenter=None, span=6.0, nq=100):
        """best-aspect rectangle of area ~S (area computed exactly incl. b>=1 cut): coarse scan then golden section on
        k = ln(X/Y). returns (area, integral, aspect X/Y, k)."""
        def ev(k, nqq=nq):
            asp = math.exp(k)
            Y = math.sqrt(S / (2 * asp))
            X = asp * Y
            A, I = self.region(self.rect_rad(X, Y), model, nq=nqq)
            return I / A, A, I
        kc = 0.0 if kcenter is None else kcenter
        ks = np.linspace(kc - span, kc + span, 13)
        vals = [ev(k, 60)[0] for k in ks]
        j = int(np.argmax(vals))
        a, b = ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]
        g = (math.sqrt(5) - 1) / 2
        c1, c2 = b - g * (b - a), a + g * (b - a)
        f1, f2 = ev(c1)[0], ev(c2)[0]
        for _ in range(14):
            if f1 > f2:
                b, c2, f2 = c2, c1, f1
                c1 = b - g * (b - a)
                f1 = ev(c1)[0]
            else:
                a, c1, f1 = c1, c2, f2
                c2 = a + g * (b - a)
                f2 = ev(c2)[0]
        k = 0.5 * (a + b)
        v, A, I = ev(k, 160)
        return (A, I, math.exp(k), k)


# ----------------------------------------------------------------------------- smoothness models
class DickmanModel:
    """ln D = ln P_F + ln P_G; P = LPTable((lnN + alpha)/lnB)."""

    def __init__(self, tabF, tabG, lnBF, lnBG, alphaF, alphaG):
        self.tF, self.tG, self.bF, self.bG, self.aF, self.aG = tabF, tabG, lnBF, lnBG, alphaF, alphaG

    def lnD(self, lF, lG):
        return self.tF.lnp((lF + self.aF) / self.bF) + self.tG.lnp((lG + self.aG) / self.bG)


class SilvermanModel:
    """ln D = -u ln u - v ln v, u = lnN/L (x<=1 -> 1). No alpha, no large primes (D4's model)."""

    def __init__(self, L):
        self.L = L

    def _g(self, x):
        x = np.maximum(x, 1.0)
        return -x * np.log(x)

    def lnD(self, lF, lG):
        return self._g(lF / self.L) + self._g(lG / self.L)
