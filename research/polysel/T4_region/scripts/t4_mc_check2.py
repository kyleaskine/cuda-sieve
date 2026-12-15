#!/usr/bin/env python3
"""Independent Monte-Carlo check of the polar integrator (CADO c110, M2): in a box |x|<=X1, sqrt(skew)<=y<=Y1 (skewed plane), compare
area and integral of D over {D >= lambda} and over a rectangle from uniform random samples (no polar grid) with the polar code's numbers
for the same sets (same lambda, rectangle clipped to the box)."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4_final import ROW, POLY, RUN, build_models
label = sys.argv[1] if len(sys.argv) > 1 else 'c110'
S0 = float(sys.argv[2]) if len(sys.argv) > 2 else 5.793e12
p = parse_poly(RUN + POLY[label]); aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
model = build_models(label, aF, aG)[0]['M2']
sq = math.sqrt(p['skew']); c = [float(x) for x in p['c']]; y1, y0 = float(p['Y1']), float(p['Y0'])
R = Rays(p['c'], p['skew'], dphi=0.002, Gfun=lambda a, b: y1 * a + y0 * b)
rad, A, I, lam = R.level_set(S0, model)
X1, Y1 = 3.0 * math.sqrt(S0), 1.5 * math.sqrt(S0)
box = np.minimum(rad, np.minimum(X1 / np.maximum(np.abs(np.tanh(R.phi)), 1e-300), Y1 * np.cosh(R.phi)))
Ab, Ib = R.region(box, model, nq=200)
# rectangle (best aspect from polar): X=aspect*Y, area S0, clipped to the box (it lies inside by construction when aspect<=3)
br = R.best_rect(S0, model, span=3.0); Yr = math.sqrt(S0 / (2 * br[2])); Xr = br[2] * Yr
Ar, Ir = R.region(R.rect_rad(Xr, Yr), model, nq=200)
print(f"{label} polar: level set in box: area {Ab:.4e} integral {Ib:.4e} ; rect X={Xr:.3e} Y={Yr:.3e}: area {Ar:.4e} integral {Ir:.4e}; lam(ln)={lam:.3f}")
rng = np.random.default_rng(7)
tot = np.zeros(4); N = 0
for it in range(50):
    n = 2_000_000
    x = rng.uniform(-X1, X1, n); y = rng.uniform(sq, Y1, n)
    a, b = sq * x, y / sq
    F = sum(ci * a ** i * b ** (5 - i) for i, ci in enumerate(c)); G = y1 * a + y0 * b
    lD = model.lnD(np.log(np.abs(F) + 1e-300), np.log(np.abs(G) + 1e-300)); D = np.exp(lD)
    m1 = lD >= lam; m2 = (np.abs(x) <= Xr) & (y <= Yr)
    tot += [m1.sum(), D[m1].sum(), m2.sum(), D[m2].sum()]; N += n
Abox = 2 * X1 * (Y1 - sq)
f = Abox / N
print(f"MC ({N} samples, box area {Abox:.3e}): level set area {tot[0]*f:.4e} (+-{math.sqrt(tot[0])*f:.1e}) integral {tot[1]*f:.4e} ; rect area {tot[2]*f:.4e} integral {tot[3]*f:.4e}")
print(f"MC/polar: level area {tot[0]*f/Ab:.4f} level integral {tot[1]*f/Ib:.4f} ; rect area {tot[2]*f/Ar:.4f} rect integral {tot[3]*f/Ir:.4f}")
print(f"MC rect/level (per area, within box) = {(tot[3]/tot[2])/(tot[1]/tot[0]):.4f} ; polar = {(Ir/Ar)/(Ib/Ab):.4f}")
