#!/usr/bin/env python3
"""E5: for the degree-5 example in poly.json, compare region shapes of equal area S:
   (opt) level set {D >= lambda} (bathtub principle), (rect) best axis-parallel rectangle in skewed coords,
   (ell) best ellipse (axes ratio free), (disc) half disc.  D(a,b)=rho(u_F) rho(u_G).  All regions star-shaped about origin."""
import json, math, sys, numpy as np
from e2_practical_model import lrho_v
P = json.load(open('poly.json'))
c = [float(x) for x in P['f']]; m = float(P['m']); af = P['alpha_f']; ag = P['alpha_g']; s0 = P['skew']; lnB0 = P['lnB']
d = 5
def build(skew, lnB, NT=6000, NR=700, rmin=1.0, rmax=1e13):
    th = (np.arange(NT)+0.5)*math.pi/NT
    lr = np.linspace(math.log(rmin), math.log(rmax), NR)
    ct, st = np.cos(th), np.sin(th)
    sq = math.sqrt(skew)
    # a = sq*x, b = y/sq ; x=r cos, y=r sin  (r in skewed coordinates, area element preserved)
    ca, cb = sq*ct, st/sq
    Fth = sum(ci*ca**i*cb**(d-i) for i, ci in enumerate(c))   # F(a,b)=r^d * Fth
    Gth = ca - m*cb
    lF = np.log(np.abs(Fth)+1e-300)[:, None] + d*lr[None, :]
    lG = np.log(np.abs(Gth)+1e-300)[:, None] + lr[None, :]
    Dn = np.exp(lrho_v((lF+af)/lnB) + lrho_v((lG+ag)/lnB))   # NT x NR, decreasing in r
    # cumulative integral of D*r dr = D r^2 dlnr (trapezoid in ln r), plus inner disc piece
    r2 = np.exp(2*lr)
    integrand = Dn*r2[None, :]
    cum = np.zeros_like(Dn)
    cum[:, 0] = Dn[:, 0]*r2[0]/2
    dl = lr[1]-lr[0]
    cum[:, 1:] = cum[:, :1] + np.cumsum(0.5*(integrand[:, 1:]+integrand[:, :-1])*dl, axis=1)
    return th, lr, Dn, cum
def area_of(rstar_idx_frac, lr):
    pass
SKEW = [1.0]
def cum_at(th, lr, cum, rad):
    lrv = np.log(np.maximum(rad, np.exp(lr[0])))
    idx = np.clip((lrv-lr[0])/(lr[1]-lr[0]), 0, len(lr)-1.000001)
    i0 = idx.astype(int); w = idx-i0
    return cum[np.arange(len(th)), i0]*(1-w) + cum[np.arange(len(th)), i0+1]*w
def region_yield(th, lr, cum, rad):
    """rad[j] = outer radius at angle j (skewed coords); region = {b >= 1, r <= rad}. returns (area, integral)"""
    dth = th[1]-th[0]
    rmin = math.sqrt(SKEW[0])/np.sin(th)            # b = r sin(th)/sqrt(skew) >= 1
    rad = np.maximum(rad, rmin)
    area = 0.5*np.sum(rad**2 - rmin**2)*dth
    val = cum_at(th, lr, cum, rad) - cum_at(th, lr, cum, rmin)
    return area, float(np.sum(val)*dth)
def opt_region(th, lr, Dn, S):
    NT = len(th)
    lo, hi = -80.0, 0.0
    for _ in range(80):
        mid = 0.5*(lo+hi); lam = math.exp(mid)
        below = Dn < lam           # NT x NR ; D decreasing in r so first True index = boundary
        first = np.where(below.any(axis=1), below.argmax(axis=1), len(lr)-1)
        rad = np.exp(lr[first])
        rmin = math.sqrt(SKEW[0])/np.sin(th)
        rad = np.maximum(rad, rmin)
        area = 0.5*np.sum(rad**2 - rmin**2)*(th[1]-th[0])
        if area > S: lo = mid
        else: hi = mid
    return rad
def run(S, skew, lnB, tag):
    SKEW[0] = skew
    th, lr, Dn, cum = build(skew, lnB)
    out = {}
    rad = opt_region(th, lr, Dn, S)
    A, I = region_yield(th, lr, cum, rad); out['opt'] = (A, I/A)
    # rectangles: |x|<=X, 0<y<=Y with 2XY = S, aspect X/Y = e^k
    best = (0, None)
    for k in np.linspace(-6, 6, 241):
        asp = math.exp(k); Y = math.sqrt(S/(2*asp)); X = asp*Y
        rr = np.minimum(X/np.maximum(np.abs(np.cos(th)), 1e-12), Y/np.maximum(np.sin(th), 1e-12))
        A, I = region_yield(th, lr, cum, rr)
        # scale to exactly S by recomputing is unnecessary: area equals S up to grid error; normalise by A
        if I/A > best[0]: best = (I/A, (asp, A))
    out['rect'] = (best[1][1], best[0], best[1][0])
    bestE = (0, None)
    for k in np.linspace(-6, 6, 241):
        asp = math.exp(k)   # semi-axes ratio X/Y, area of half ellipse = pi X Y/2 = S
        Y = math.sqrt(2*S/(math.pi*asp)); X = asp*Y
        rr = 1.0/np.sqrt((np.cos(th)/X)**2 + (np.sin(th)/Y)**2)
        A, I = region_yield(th, lr, cum, rr)
        if I/A > bestE[0]: bestE = (I/A, (asp, A))
    out['ell'] = (bestE[1][1], bestE[0], bestE[1][0])
    rr = np.full_like(th, math.sqrt(2*S/math.pi)); A, I = region_yield(th, lr, cum, rr); out['disc'] = (A, I/A)
    # square (aspect 1)
    Y = math.sqrt(S/2); X = Y
    rr = np.minimum(X/np.maximum(np.abs(np.cos(th)), 1e-12), Y/np.maximum(np.sin(th), 1e-12)); A, I = region_yield(th, lr, cum, rr); out['square'] = (A, I/A)
    # shape stats of optimum
    pts = np.stack([rad*np.cos(th), rad*np.sin(th)], 1)
    from scipy.spatial import ConvexHull
    hull = ConvexHull(np.vstack([pts, [[0, 0]]]))
    print(f"--- {tag}: S={S:.2e} skew={skew:.1f} lnB={lnB:.2f}")
    Yopt = out['opt'][1]
    for k in ('opt', 'rect', 'ell', 'disc', 'square'):
        v = out[k]; print(f"  {k:6s} area/S={v[0]/S:.3f}  Y={v[1]:.4e}  Y/Yopt={v[1]/Yopt:.4f}" + (f"  best aspect X/Y={v[2]:.3g}" if len(v) > 2 else ""))
    print(f"  optimum: rmax/rmin={rad.max()/rad.min():.2f}  hull area / region area = {hull.volume/out['opt'][0]:.3f}  (1 = convex)")
    # where are the wings
    j = np.argmax(rad); print(f"  wing at theta={th[j]:.4f} rad (skewed coords), r*={rad[j]:.3e}; r* at pi/2={rad[len(th)//2]:.3e}")
    return out
if __name__ == '__main__':
    for lnB in (math.log(1e9),):
        for S in (1e13, 1e15, 1e17):
            run(S, s0, lnB, 'best skew from E')
    run(1e15, 1.0, math.log(1e9), 'skew 1 (no skew), for reference')
