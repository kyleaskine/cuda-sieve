#!/usr/bin/env python3
"""2x2+ cross: polynomial x yield function. rect/level at equal area (per-area yield ratio), and area ratio at equal yield."""
import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
RUN = '/home/harryw/cuda-sieve-experimental/third_party/work/polysel/runs/'
P5 = json.load(open('/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5/poly.json'))
polys = {
 'C5rand(c5=148,skew665)': dict(c=[int(x) for x in P5['f']], skew=P5['skew'], G=lambda a, b, m=float(P5['m']): a - m * b),
}
for nm, path in (('CADO c110', 'c110_x3_w0/cado/nfs.poly'), ('CADO c135', 'c135_x1_w1/cado/nfs.poly')):
    p = parse_poly(RUN + path)
    polys[nm] = dict(c=p['c'], skew=p['skew'], G=lambda a, b, y1=float(p['Y1']), y0=float(p['Y0']): y1 * a + y0 * b)
def models():
    lnB = math.log(1e9)
    t = LPTable(lnB, 0, 0, 0)
    yield 'Dickman B=1e9 no-alpha', DickmanModel(t, t, lnB, lnB, 0.0, 0.0)
    L = math.log(1e9 * math.log(1e9))
    yield 'Silverman L=ln(B lnB), B=1e9', SilvermanModel(L)
def ratio(R, model, S):
    rad, A, I, lam = R.level_set(S, model)
    br = R.best_rect(S, model)
    return (br[1] / br[0]) / (I / A), br[2], I / A
if __name__ == '__main__':
    for pn, p in polys.items():
        R = Rays(p['c'], p['skew'], dphi=0.004, Gfun=p['G'])
        for mn, mod in models():
            for S in (1e13, 1e15, 1e17):
                r, asp, y = ratio(R, mod, S)
                print(f"{pn:24s} {mn:32s} S={S:.0e}: rect/level = {r:.4f}  (best aspect X/Y {asp:.3g}, level Y/area {y:.3e})", flush=True)
