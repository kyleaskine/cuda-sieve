#!/usr/bin/env python3
"""Murphy E and the David-Zimmermann ranking function E' (and variants) for CADO-format polynomials.

Standalone: Python ints, numpy, scipy; optional cypari2 (root finding mod p for large p) from the user site.
Run with `python3 -I`. No GPU, no external binary needed. Notes and derivations: ../notes.md

Conventions (CADO): f(x) = c_d x^d + ... + c_0 (algebraic side, "side 1", smoothness bound Bf, lpb1),
g(x) = Y1 x + Y0 (rational side, "side 0", Bg, lpb0).  F(a,b) = sum c_i a^i b^(d-i), G(a,b) = Y1 a + Y0 b.

Public API (all documented in notes.md section 1):
  read_poly(path) -> Poly
  murphy_e(poly, Bf, Bg, area, K=1000, B=2000)            == CADO `score` (ellipse form, no 6/pi^2)
  eprime(poly, area, Bf=.., Bg=.., B=2000, cut=6, ...)      E' with the printed defects of Algorithm 1 fixed
  prime_moments / y_moments                                 E[X_p], Var[X_p] (exact, Fractions in the hard cases)
  dva(coeffs, p, w, printed_defect=False)                   Algorithm 1 (corrected; flag reproduces the printed bug)
  smooth_rho(B), smooth_lp(lim, lpb, mfb, nlp)              smoothness-probability functions of the log size x
"""
import math
import os
import re
import sys
from fractions import Fraction

import numpy as np
from scipy import stats

try:  # optional: root finding mod p for p beyond brute force (user site is appended, never prepended)
    import site
    _us = site.getusersitepackages()
    if os.path.isdir(_us) and _us not in sys.path:
        sys.path.append(_us)
    import cypari2
    _PARI = cypari2.Pari()
except Exception:  # pragma: no cover
    _PARI = None

BRUTE_MAX = 3000 if _PARI is not None else 10 ** 9  # brute-force root finding up to this p
G_ALPHA_CONST = 0.569959993064325  # CADO: alpha of a linear polynomial (sum_p ln p/(p^2-1) over all primes)


# ----------------------------------------------------------------------------------------------- polynomial files
class Poly:
    def __init__(self, c, Y0, Y1, skew=1.0, n=None):
        self.c = [int(x) for x in c]          # c[0..d]
        self.Y0, self.Y1 = int(Y0), int(Y1)
        self.skew = float(skew)
        self.n = n

    @property
    def d(self):
        return len(self.c) - 1

    def __repr__(self):
        return 'Poly(d=%d skew=%g)' % (self.d, self.skew)


def read_poly(path):
    """CADO format: lines `n:`, `skew:`, `c0:`..`cd:`, `Y0:`, `Y1:`. Other lines ignored."""
    kv = {}
    for line in open(path):
        m = re.match(r'\s*(n|skew|c\d+|Y0|Y1)\s*:\s*(\S+)', line)
        if m:
            kv[m.group(1)] = m.group(2)
    d = max(int(k[1:]) for k in kv if re.fullmatch(r'c\d+', k))
    c = [int(kv.get('c%d' % i, 0)) for i in range(d + 1)]
    return Poly(c, kv['Y0'], kv['Y1'], float(kv.get('skew', 1.0)), int(kv['n']) if 'n' in kv else None)


def primes_upto(B):
    B = int(B)
    s = np.ones(B + 1, dtype=bool)
    s[:2] = False
    for i in range(2, int(B ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


# ----------------------------------------------------------------------------------------------- Dickman rho
_RHO_H = 1.0 / 2048
_RHO_U = None
_RHO_R = None


def _rho_trap(n, umax):
    """rho on u = j/n by stepping rho'(u) = -rho(u-1)/u over unit intervals (trapezoid, error O(1/n^2))."""
    h = 1.0 / n
    u = np.arange(0, umax * n + 1) * h
    r = np.ones_like(u)
    for k in range(1, umax):               # interval [k, k+1] needs rho on [k-1, k]
        lo, hi = k * n, (k + 1) * n
        integrand = r[lo - n:hi - n + 1] / u[lo:hi + 1]
        cum = np.concatenate([[0.0], np.cumsum((integrand[1:] + integrand[:-1]) * 0.5 * h)])
        r[lo:hi + 1] = r[lo] - cum
    return u, r


def _rho_table(umax=64):
    """rho on u = j/2048 (Richardson extrapolation of the trapezoid scheme at steps 1/2048 and 1/4096: O(h^4))."""
    global _RHO_U, _RHO_R
    if _RHO_R is not None:
        return _RHO_U, _RHO_R
    u1, r1 = _rho_trap(2048, umax)
    _, r2 = _rho_trap(4096, umax)
    _RHO_U, _RHO_R = u1, (4 * r2[::2] - r1) / 3
    return _RHO_U, _RHO_R


def dickman_rho(u):
    """Dickman rho; 0 for u<0 (CADO convention), 1 on [0,1]. Vectorised."""
    U, R = _rho_table()
    u = np.asarray(u, dtype=float)
    return np.interp(u, U, R, left=0.0, right=0.0)


# ----------------------------------------------------------------------------------------------- roots mod p
def _roots_brute(cm, p):
    x = np.arange(p, dtype=np.int64)
    acc = np.zeros(p, dtype=np.int64)
    for c in reversed(cm):
        acc = (acc * x + c) % p
    return [int(r) for r in np.nonzero(acc == 0)[0]]


def roots_mod_p(coeffs, p):
    """Distinct roots in F_p of the polynomial (coeffs low->high, ints), after reduction mod p.
    Returns None if the polynomial is identically 0 mod p. Degree-0 nonzero: []."""
    cm = [c % p for c in coeffs]
    while cm and cm[-1] == 0:
        cm.pop()
    if not cm:
        return None
    if len(cm) == 1:
        return []
    if p <= BRUTE_MAX or _PARI is None:
        return _roots_brute(cm, p)
    r = _PARI.polrootsmod(_PARI.Pol(cm[::-1]), p)
    return sorted(int(x.lift()) for x in r)


def _eval_deriv_mod(cm, r, p):
    s = 0
    for i in range(len(cm) - 1, 0, -1):
        s = (s * r + i * cm[i]) % p
    return s


# ----------------------------------------------------------------------------------------------- Algorithm 1 / 2
def _val_content(cs, p):
    """p-adic valuation of the content (min over nonzero coeffs); None if all zero."""
    best = None
    for c in cs:
        if c:
            v = 0
            while c % p == 0:
                c //= p
                v += 1
            best = v if best is None else min(best, v)
            if best == 0:
                return 0
    return best


def _taylor_shift(cs, r):
    """coefficients (low->high) of f(x + r), exact ints."""
    a = list(cs)
    d = len(a) - 1
    for i in range(d):
        for j in range(d - 1, i - 1, -1):
            a[j] = a[j] + r * a[j + 1]
    return a


def _child(f0, r, p):
    a = _taylor_shift(f0, r)
    return [a[i] * p ** i for i in range(len(a))]


def dva(cs, p, w=0, printed_defect=False, _depth=0):
    """Algorithm 1 (DistValuationAffine), exact (Fractions). For x uniform in Z_p and v(.) the p-adic valuation of f(x):
    returns (E, F) with E = E[v(f(x))] (excluding w) and F = E[(w + v(f(x)))^2].
    Corrected initialisation: F starts at (w+v)^2 (the printed pseudo-code starts at the OLD w squared, see notes.md 2);
    printed_defect=True reproduces the printed algorithm."""
    if _depth > 400:
        raise RuntimeError('dva: recursion too deep (is f squarefree?)')
    v = _val_content(cs, p)
    if v is None:
        raise ValueError('zero polynomial')
    f0 = [c // p ** v for c in cs]
    W = w + v
    E = Fraction(v)
    F = Fraction((w if printed_defect else W) ** 2)
    roots = roots_mod_p(f0, p)
    cm = [c % p for c in f0]
    while cm and cm[-1] == 0:
        cm.pop()
    for r in roots:
        if _eval_deriv_mod(cm, r, p) != 0:
            E += Fraction(1, p - 1)
            F += Fraction(2 * W, p - 1) + Fraction(p + 1, (p - 1) ** 2)
        else:
            Er, Fr = dva(_child(f0, r, p), p, W, printed_defect, _depth + 1)
            E += Er / p
            F += Fr / p - Fraction(W * W, p)
    return E, F


def _rev_scaled(cs, p):
    d = len(cs) - 1
    return [cs[d - i] * p ** i for i in range(d + 1)]


def dist_valuation(cs, p, printed_defect=False):
    """Algorithm 2: (E[X_p], Var[X_p]) for coprime random (a,b), exact Fractions."""
    Ea, Fa = dva(cs, p, 0, printed_defect)
    Ep, Fp = dva(_rev_scaled(cs, p), p, 0, printed_defect)
    E = (p * Ea + Ep) / (p + 1)
    F = (p * Fa + Fp) / (p + 1)
    return E, F - E * E


def _classify(cs, p):
    """Fast-path test: p not dividing the content, all roots mod p (incl. infinity) simple.
    Returns q (number of distinct roots in P^1(F_p)) or None when the exact recursion is needed."""
    cm = [c % p for c in cs]
    if not any(cm):
        return None
    m = 0
    while cm[-1] == 0:
        cm.pop()
        m += 1
    if m >= 2:
        return None
    roots = roots_mod_p(cs, p)
    for r in roots:
        if _eval_deriv_mod(cm, r, p) == 0:
            return None
    return len(roots) + m


def prime_moments(cs, p, printed_defect=False):
    """(E[X_p], Var[X_p]) as floats; closed form when the roots mod p are all simple, Algorithm 2 otherwise."""
    q = None if printed_defect else _classify(cs, p)
    if q is not None:
        e = q * p / (p * p - 1.0)
        return e, q * p / (p - 1.0) ** 2 - e * e
    E, V = dist_valuation(cs, p, printed_defect)
    return float(E), float(V)


class YMoments:
    """Moments of Y = sum_{p<=B} X_p ln p (valuations independent across primes)."""
    pass


def y_moments(cs, B, linear=False, per_prime=False):
    """E[Y], Var[Y], c, alpha for the polynomial with coefficients cs (low->high) and bound B."""
    ps = primes_upto(B)
    lp = np.log(ps.astype(float))
    c = float(np.sum(lp / (ps - 1.0)))
    ex = np.empty(len(ps))
    vx = np.empty(len(ps))
    kind = []
    for i, p in enumerate(ps):
        p = int(p)
        if linear:
            ex[i], vx[i] = p / (p * p - 1.0), p / (p - 1.0) ** 2 - (p / (p * p - 1.0)) ** 2
            kind.append(1)
            continue
        q = _classify(cs, p)
        if q is not None:
            ex[i] = q * p / (p * p - 1.0)
            vx[i] = q * p / (p - 1.0) ** 2 - ex[i] ** 2
            kind.append(q)
        else:
            E, V = dist_valuation(cs, p)
            ex[i], vx[i] = float(E), float(V)
            kind.append(None)
    out = YMoments()
    out.primes, out.EX, out.VX, out.kind = ps, ex, vx, kind
    out.EY = float(np.sum(ex * lp))
    out.VarY = float(np.sum(vx * lp * lp))
    out.c = c
    out.alpha = c - out.EY
    out.B = B
    return out


def alpha(poly_or_cs, B=2000):
    """alpha(f, B) (CADO get_alpha). Linear polynomials: CADO's constant."""
    cs = poly_or_cs.c if isinstance(poly_or_cs, Poly) else poly_or_cs
    if len(cs) == 2:
        return G_ALPHA_CONST
    return y_moments(cs, B).alpha


# ----------------------------------------------------------------------------------------------- exact law of Y
def _gf(cs, p, s, depth=0):
    """E[s^{v(f(x))}] for x uniform in Z_p (s: complex ndarray)."""
    if depth > 400:
        raise RuntimeError('gf: recursion too deep')
    v = _val_content(cs, p)
    f0 = [c // p ** v for c in cs]
    cm = [c % p for c in f0]
    while cm and cm[-1] == 0:
        cm.pop()
    roots = roots_mod_p(f0, p)
    res = np.full(s.shape, (p - len(roots)) / p, dtype=complex)
    simple = (1.0 / p) * (1 - 1.0 / p) * s / (1 - s / p)
    for r in roots:
        if _eval_deriv_mod(cm, r, p) != 0:
            res = res + simple
        else:
            res = res + _gf(_child(f0, r, p), p, s, depth + 1) / p
    return s ** v * res


def prime_gf(cs, p, s, q=None):
    """E[s^{X_p}] for coprime random (a,b): characteristic/generating function of the valuation law."""
    if q is None:
        q = _classify(cs, p)
    if q is not None:
        z = q / (p + 1.0)
        return 1 - z + z * (1 - 1.0 / p) * s / (1 - s / p)
    return (p * _gf(cs, p, s) + _gf(_rev_scaled(cs, p), p, s)) / (p + 1.0)


def y_pdf_exact(ym, cs, T=256.0, N=1 << 14, sigma=0.05, t_start=-1.0):
    """Density of Y on the grid t_j = t_start + j*T/N, as the product of the exact per-prime laws (independence across
    primes), smoothed by a Gaussian of sd `sigma` (the atoms sit at sums of k ln p). Returns (t, pdf)."""
    h = T / N
    w = 2 * np.pi * np.arange(N // 2 + 1) / T
    logphi = np.zeros(len(w), dtype=complex)
    for i, p in enumerate(ym.primes):
        p = int(p)
        s = np.exp(1j * w * math.log(p))
        logphi += np.log(prime_gf(cs, p, s, ym.kind[i]))
    phi = np.exp(logphi) * np.exp(-0.5 * (sigma * w) ** 2) * np.exp(-1j * w * t_start)
    pmf = np.fft.irfft(np.conj(phi), N)      # density of Y at t_start + j h, times h
    pdf = np.maximum(pmf, 0) / h
    return t_start + np.arange(N) * h, pdf


# ----------------------------------------------------------------------------------------------- laws of Y
class YLaw:
    """Law of Y used in E'. kind in {'ncx2','gamma','clamp','exact'}; `mass(edges)` = probability mass per bin."""

    def __init__(self, kind, params, note=''):
        self.kind, self.params, self.note = kind, params, note

    def cdf(self, t):
        t = np.asarray(t, float)
        if self.kind == 'ncx2' or self.kind == 'clamp':
            k, lam = self.params
            return stats.ncx2.cdf(t, k, lam)
        if self.kind == 'gamma':
            a, scale = self.params
            return stats.gamma.cdf(t, a, scale=scale)
        if self.kind == 'exact':
            tg, pdf = self.params
            h = tg[1] - tg[0]
            cum = np.concatenate([[0.0], np.cumsum(pdf) * h])
            return np.interp(t, np.concatenate([tg - h / 2, [tg[-1] + h / 2]]), cum)
        raise ValueError(self.kind)


def fit_law(EY, VarY, fallback='gamma', exact=None, k_min=1e-3):
    """Two-moment non-central chi-squared fit: mean k+lam, variance 2(k+2 lam) => lam = Var/2 - E, k = 2E - Var/2.
    Exists iff 2E <= Var <= 4E. Otherwise `fallback`: 'gamma' (moment-matched gamma), 'clamp' (k=k_min, lam=E-k_min: mean kept,
    variance becomes ~4E), 'exact' (pass exact=(t,pdf)), 'nan' (return None)."""
    lam = VarY / 2 - EY
    k = 2 * EY - VarY / 2
    if k >= k_min and lam >= 0:
        return YLaw('ncx2', (k, lam))
    if fallback == 'gamma':
        return YLaw('gamma', (EY * EY / VarY, VarY / EY), 'chi2 fit absent: k=%.3f lam=%.3f' % (k, lam))
    if fallback == 'clamp':
        return YLaw('clamp', (k_min, max(EY - k_min, 0.0)), 'chi2 fit absent: k=%.3f lam=%.3f' % (k, lam))
    if fallback == 'exact':
        return YLaw('exact', exact, 'chi2 fit absent: k=%.3f lam=%.3f' % (k, lam))
    return None


# ----------------------------------------------------------------------------------------------- smoothness functions
class SmoothFn:
    """P(x): probability that a number of log-size x (natural log, shifted by alpha) is relation-useful on one side."""

    def __init__(self, fn, desc):
        self.fn, self.desc = fn, desc

    def __call__(self, x):
        return self.fn(np.asarray(x, float))

    def __repr__(self):
        return self.desc


def smooth_rho(B):
    """Murphy/CADO: P(x) = rho(x / ln B)."""
    lb = math.log(B)
    return SmoothFn(lambda x: dickman_rho(x / lb), 'rho(x/ln %g)' % B)


_LP_CACHE = {}


def smooth_lp(lim, lpb, mfb=None, nlp=2, step=0.01, xmax=500.0):
    """Large-prime-aware smoothness probability (derivation: notes.md section 4).
    A number n of log-size x is useful if n = m * c with m lim-smooth and c a product of at most nlp primes in (lim, 2^lpb],
    c <= 2^mfb. Heuristic density (first order, Dickman-type):
      P(x) = min(1, rho(x/ln lim) + int_{ln lim}^{ln L} rho((x-t)/ln lim) dt/t
                      + int int_{ln lim < t1 <= t2 <= ln L, t1+t2 <= mfb ln 2} rho((x-t1-t2)/ln lim) dt1 dt2/(t1 t2) ),  L=2^lpb.
    The pair integral is reduced to a 1-D convolution with w2(s) = ln((s-tlo)/tlo)/s, tlo = max(ln lim, s-ln L).
    Evaluated on a grid of spacing `step` (direct convolution, no FFT noise floor) and interpolated."""
    key = (float(lim), float(lpb), None if mfb is None else float(mfb), int(nlp), step, xmax)
    if key in _LP_CACHE:
        return _LP_CACHE[key]
    lb, lL = math.log(lim), lpb * math.log(2.0)
    mfbln = (mfb if mfb is not None else 2 * lpb) * math.log(2.0)
    n = int(xmax / step)
    x = np.arange(n) * step
    rho_g = dickman_rho(x / lb)
    P = rho_g.copy()
    if nlp >= 1 and lL > lb:
        w1 = np.zeros(n)
        i0, i1 = int(math.ceil(lb / step)), min(n - 1, int(lL / step))
        s = np.arange(i0, i1 + 1) * step
        w1[i0:i1 + 1] = 1.0 / s
        P += np.convolve(rho_g, w1[:i1 + 1])[:n] * step
    if nlp >= 2 and lL > lb:
        w2 = np.zeros(n)
        i0, i1 = int(math.ceil(2 * lb / step)), min(n - 1, int(min(2 * lL, mfbln) / step))
        if i1 >= i0:
            s = np.arange(i0, i1 + 1) * step
            tlo = np.maximum(lb, s - lL)
            ok = s / 2 > tlo
            vals = np.zeros_like(s)
            vals[ok] = np.log((s[ok] - tlo[ok]) / tlo[ok]) / s[ok]
            w2[i0:i1 + 1] = vals
            P += np.convolve(rho_g, w2[:i1 + 1])[:n] * step
    P = np.minimum(P, 1.0)
    logP = np.log(np.maximum(P, 1e-300))        # interpolate log P (smooth, nearly linear) rather than P
    fn = SmoothFn(lambda xx: np.where((xx < 0) | (xx > x[-1]), 0.0, np.exp(np.interp(xx, x, logP))),
                  'lp(lim=%g, lpb=%g, mfb=%s, nlp=%d)' % (lim, lpb, mfb, nlp))
    fn.grid = (x, P)
    _LP_CACHE[key] = fn
    return fn


# ----------------------------------------------------------------------------------------------- evaluation points
def _points(poly, area, K=1000, region='ellipse', nx=900):
    """Sample points (xi, yi) and weights. 'ellipse' = CADO MurphyE (K angles on the curve x=sqrt(area*skew) cos t,
    y=sqrt(area/skew) sin t); 'rect' = midpoint grid of the rectangle |a|<=x, 0<b<=y (area-integral form)."""
    x = math.sqrt(area * poly.skew)
    y = math.sqrt(area / poly.skew)
    if region == 'ellipse':
        t = math.pi / K * (np.arange(K) + 0.5)
        return x * np.cos(t), y * np.sin(t)
    if region == 'rect':
        a = (np.arange(nx) + 0.5) / nx * 2 * x - x
        b = (np.arange(nx) + 0.5) / nx * y
        A, Bm = np.meshgrid(a, b)
        return A.ravel(), Bm.ravel()
    raise ValueError(region)


def log_abs_F(cs, xs, ys):
    """ln |F(x,y)| for float arrays (homogeneous evaluation in doubles, as CADO)."""
    d = len(cs) - 1
    tot = np.zeros_like(xs)
    for i, c in enumerate(cs):
        tot = tot + float(c) * xs ** i * ys ** (d - i)
    return np.log(np.maximum(np.abs(tot), 1e-300))


def log_abs_G(poly, xs, ys):
    return np.log(np.maximum(np.abs(float(poly.Y1) * xs + float(poly.Y0) * ys), 1e-300))


# ----------------------------------------------------------------------------------------------- E and E'
def murphy_e(poly, Bf=None, Bg=None, area=None, K=1000, B=2000, region='ellipse', nx=900, coprime=False,
             smooth_f=None, smooth_g=None, alpha_f=None, return_info=False):
    """Murphy E. Default = CADO MurphyE: mean over K angles of rho(uf) rho(ug), u = (ln|F|+alpha)/ln Bf.
    region='rect': mean over the rectangle (paper eq. 2 up to the 6/pi^2 factor, coprime=True multiplies it in)."""
    sf = smooth_f or smooth_rho(Bf)
    sg = smooth_g or smooth_rho(Bg)
    xs, ys = _points(poly, area, K, region, nx)
    af = alpha(poly.c, B) if alpha_f is None else alpha_f
    ag = G_ALPHA_CONST
    Lf, Lg = log_abs_F(poly.c, xs, ys), log_abs_G(poly, xs, ys)
    pf, pg = sf(Lf + af), sg(Lg + ag)
    E = float(np.mean(pf * pg)) * (6 / math.pi ** 2 if coprime else 1.0)
    return (E, dict(alpha_f=af, alpha_g=ag)) if return_info else E


def eprime(poly, area, Bf=None, Bg=None, B=2000, cut=6.0, K=1000, fallback='gamma', smooth_f=None, smooth_g=None,
           region='ellipse', nx=900, coprime=False, nbins=2000, renorm=False, law=None, return_info=False,
           printed_defect=False):
    """E' (David-Zimmermann): rho(.) on the f side replaced by its expectation over the law of mu = c - Y,
    Y = log of the B-smooth part of F(a,b); the t = Y integral runs over [0, cut*c] (paper: cut=6).
    law: None (two-moment non-central chi-squared fit with `fallback` when it does not exist) or 'exact'
    (product of exact per-prime laws; no fit, no cut-off problem beyond `cut`).
    smooth_f / smooth_g: SmoothFn objects (default rho with bound Bf / Bg); pass smooth_lp(...) for the large-prime-aware
    per-side version. renorm=True divides by the law mass inside [0, cut c]."""
    sf = smooth_f or smooth_rho(Bf)
    sg = smooth_g or smooth_rho(Bg)
    cs = poly.c
    ym = y_moments(cs, B) if not printed_defect else _y_moments_printed(cs, B)
    exact = None
    if law == 'exact' or fallback == 'exact':
        exact = y_pdf_exact(ym, cs)
    if law == 'exact':
        lw = YLaw('exact', exact)
    else:
        lw = fit_law(ym.EY, ym.VarY, fallback, exact)
    info = dict(alpha_f=ym.alpha, EY=ym.EY, VarY=ym.VarY, c=ym.c, ratio_var_over_mean=ym.VarY / ym.EY,
                k=2 * ym.EY - ym.VarY / 2, lam=ym.VarY / 2 - ym.EY, law=None if lw is None else lw.kind,
                law_note='' if lw is None else lw.note)
    if lw is None:
        return (float('nan'), info) if return_info else float('nan')
    edges = np.linspace(0.0, cut * ym.c, nbins + 1)
    mass = np.diff(lw.cdf(edges))
    mid = 0.5 * (edges[1:] + edges[:-1])
    info['mass_in_cut'] = float(mass.sum())
    if renorm:
        mass = mass / mass.sum()
    xs, ys = _points(poly, area, K, region, nx)
    Lf, Lg = log_abs_F(cs, xs, ys), log_abs_G(poly, xs, ys)
    pg = sg(Lg + G_ALPHA_CONST)
    # h(L) = sum_j mass_j * P(L + c - t_j) on a fine grid of L (h is smooth), then interpolated at the sample points
    lo, hi = max(float(Lf.min()), -30.0), float(Lf.max())
    Lg = np.linspace(lo, hi, int(min(20000, max(400, (hi - lo) / 0.01))))
    hg = np.empty(len(Lg))
    for i0 in range(0, len(Lg), 1000):
        hg[i0:i0 + 1000] = sf(Lg[i0:i0 + 1000, None] + ym.c - mid[None, :]) @ mass
    h = np.interp(Lf, Lg, hg)
    pf0 = sf(Lf + ym.alpha)
    fac = 6 / math.pi ** 2 if coprime else 1.0
    Ep = float(np.mean(h * pg)) * fac
    info['E'] = float(np.mean(pf0 * pg)) * fac
    return (Ep, info) if return_info else Ep


def _y_moments_printed(cs, B):
    """Moments with the printed (defective) Algorithm 1 for every prime (never the closed form): shows the effect of the bug."""
    ps = primes_upto(B)
    lp = np.log(ps.astype(float))
    ex = np.empty(len(ps))
    vx = np.empty(len(ps))
    for i, p in enumerate(ps):
        E, V = dist_valuation(cs, int(p), printed_defect=True)
        ex[i], vx[i] = float(E), float(V)
    out = YMoments()
    out.primes, out.EX, out.VX, out.kind = ps, ex, vx, [None] * len(ps)
    out.EY, out.VarY = float(np.sum(ex * lp)), float(np.sum(vx * lp * lp))
    out.c = float(np.sum(lp / (ps - 1.0)))
    out.alpha = out.c - out.EY
    out.B = B
    return out


def sample_Y_mc(poly_cs, B, n, M=10 ** 6, seed=1):
    """Monte Carlo of Y for random coprime (a,b), a in [-M,M), b in [1,M): exact trial division by p <= B with Python ints.
    (Direct sampling of the smooth part; a check of the independence-across-primes assumption behind eq. 4 of the paper.)"""
    rng = np.random.default_rng(seed)
    ps = [int(p) for p in primes_upto(B)]
    d = len(poly_cs) - 1
    out = np.empty(n)
    j = 0
    while j < n:
        aj, bj = int(rng.integers(-M, M)), int(rng.integers(1, M))
        if math.gcd(aj, bj) != 1:
            continue
        F = abs(sum(c * aj ** i * bj ** (d - i) for i, c in enumerate(poly_cs)))
        y = 0.0
        for p in ps:
            if F % p == 0:
                k = 0
                while F % p == 0:
                    F //= p
                    k += 1
                y += k * math.log(p)
        out[j] = y
        j += 1
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Murphy E and E-prime of a CADO polynomial file')
    ap.add_argument('poly')
    ap.add_argument('--area', type=float, required=True)
    ap.add_argument('--Bf', type=float, required=True)
    ap.add_argument('--Bg', type=float, required=True)
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--cut', type=float, default=6.0)
    ap.add_argument('--fallback', default='gamma')
    ap.add_argument('--region', default='ellipse')
    a = ap.parse_args(argv)
    p = read_poly(a.poly)
    E = murphy_e(p, a.Bf, a.Bg, a.area, B=a.B, region=a.region)
    Ep, info = eprime(p, a.area, a.Bf, a.Bg, B=a.B, cut=a.cut, fallback=a.fallback, region=a.region, return_info=True)
    print('E=%.6g  Eprime=%.6g  ratio=%.4f  %s' % (E, Ep, Ep / E, {k: (round(v, 4) if isinstance(v, float) else v)
                                                                   for k, v in info.items()}))


if __name__ == '__main__':
    main()
