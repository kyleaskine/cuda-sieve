#!/usr/bin/env python3
"""Causal dial: scale the leading coefficient of CADO's c110 polynomial down by lambda (unbalances the polynomial at the large-a/b end,
the way C5's random polynomial is unbalanced: c5*skew^5 is 8 decades below c3*skew^3). Everything else (G, alpha, model M2, S0) fixed.
Also C5's own polynomial under the c100 row (M2) and coefficient-balance numbers for both."""
import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4_final import ROW, POLY, RUN, build_models
P5 = json.load(open('/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5/poly.json'))
def scaled(c, skew):
    return ['%.1e' % (abs(ci) * skew ** i) for i, ci in enumerate(c)]
p = parse_poly(RUN + POLY['c110'])
print('CADO c110 |c_i| skew^i :', scaled(p['c'], p['skew']))
print('C5 random   |c_i| skew^i :', scaled([int(x) for x in P5['f']], P5['skew']))
aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
models, _ = build_models('c110', aF, aG)
S0 = 5.793e12
def dial(which, lam):
    c = [float(x) for x in p['c']]
    for i in which: c[i] = c[i] / lam
    R = Rays(c, p['skew'], dphi=0.004, Gfun=lambda a, b: float(p['Y1']) * a + float(p['Y0']) * b)
    rad, A, I, lam_ = R.level_set(S0, models['M2'])
    br = R.best_rect(S0, models['M2'], span=4.0)
    return (br[1] / br[0]) / (I / A)
for name, which in (('c4,c5 / lam (large a/b end)', (4, 5)), ('c0,c1 / lam (small a/b end)', (0, 1)), ('c0,c1,c4,c5 / lam', (0, 1, 4, 5))):
    for lam in (1, 1e2, 1e4, 1e6):
        r = dial(which, lam)
        print(f"  {name}: lam={lam:g}: rect/level = {r:.4f}  level gain {100*(1/r-1):.1f}%", flush=True)
# C5's polynomial under realistic c100 row bounds with its own alpha (own code)
c5 = [int(x) for x in P5['f']]; m = int(P5['m'])
aF5, _ = alpha_poly(c5, 2000); aG5, _ = alpha_poly([-m, 1], 2000)
models5, _ = build_models('c100', aF5, aG5)
R = Rays(c5, P5['skew'], dphi=0.004, Gfun=lambda a, b: a - float(m) * b)
from t4_final import solve_S_for_count
S05 = solve_S_for_count(R, models5['M2'], ROW['c100'][-1])
rad, A, I, _ = R.level_set(S05, models5['M2']); br = R.best_rect(S05, models5['M2'], span=4.0)
print(f"C5 poly (own alpha_F {aF5:.2f}, alpha_G {aG5:.2f}) under c100 row M2, S0={S05:.3e}: rect/level = {(br[1]/br[0])/(I/A):.4f}")
