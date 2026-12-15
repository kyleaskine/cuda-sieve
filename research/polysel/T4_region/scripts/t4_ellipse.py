#!/usr/bin/env python3
"""Global (a,b) plane, CADO c110/c135 (M2, S0): best rectangle vs best half-ellipse vs level set, per-area yield."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4_final import ROW, POLY, RUN, build_models
for label, S0 in (('c110', 5.793e12), ('c135', 7.631e13)):
    p = parse_poly(RUN + POLY[label]); aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
    M = build_models(label, aF, aG)[0]['M2']
    R = Rays(p['c'], p['skew'], dphi=0.004, Gfun=lambda a, b: float(p['Y1']) * a + float(p['Y0']) * b)
    rad, A, I, lam = R.level_set(S0, M); br = R.best_rect(S0, M, span=3.0)
    best = (0, None)
    for k in np.linspace(-3, 3, 61):
        asp = math.exp(k); Y = math.sqrt(2 * S0 / (math.pi * asp)); X = asp * Y
        rr = 1.0 / np.sqrt((np.tanh(R.phi) / X) ** 2 + (1.0 / np.cosh(R.phi) / Y) ** 2)
        a2, i2 = R.region(rr, M, nq=100)
        if i2 / a2 > best[0]: best = (i2 / a2, asp, a2)
    L = I / A; Rr = br[1] / br[0]; E = best[0]
    print(f"{label}: per-area yield level {L:.4e} | ellipse {E:.4e} ({E/L:.4f} of level, aspect {best[1]:.3g}) | rectangle {Rr:.4e} ({Rr/L:.4f}) | fraction of level-set gain over rect captured by ellipse = {(E-Rr)/(L-Rr):.2f}")
