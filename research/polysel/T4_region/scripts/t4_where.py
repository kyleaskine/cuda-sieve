#!/usr/bin/env python3
"""Where does the level set beat the best rectangle? Split rays by |a/b| decade; for C5's random poly (C5 model) and CADO c110 (M2)."""
import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4_final import ROW, POLY, RUN, build_models

P5 = json.load(open('/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5/poly.json'))
def report(name, c, skew, Gfun, model, S):
    R = Rays(c, skew, dphi=0.002, Gfun=Gfun)
    rad, A, I, lam = R.level_set(S, model)
    br = R.best_rect(S, model, span=4.0)
    rr = R.rect_rad(math.sqrt(S / (2 * br[2])) * br[2], math.sqrt(S / (2 * br[2])))
    absab = skew * np.abs(np.sinh(R.phi))
    print(f"{name}: S={S:.2e}  rect/level={(br[1]/br[0])/(I/A):.4f}; total level gain in yield (level-rect) = {I-br[1]:.4e} of {I:.4e}")
    sc = [float(x) for x in c]
    rt = np.roots([ci * skew ** i for i, ci in enumerate(sc)][::-1]) * skew
    print("   roots of f in a/b units:", ", ".join(f"{r.real:.3g}{'+' if r.imag>=0 else '-'}{abs(r.imag):.3g}i" for r in rt), "  (skew %.4g)" % skew)
    edges = [0, 1e-2, 1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e9, 1e12]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (absab >= lo) & (absab < hi)
        if not m.any(): continue
        def part(radx):
            rx = np.where(m, np.maximum(radx, R.rmin), R.rmin)
            return R.region(rx, model, nq=120)
        Al, Il = part(rad); Ar, Ir = part(np.maximum(rr, 0))
        print(f"   |a/b| in [{lo:g},{hi:g}): level area {Al:.3e} yield {Il:.3e} | rect area {Ar:.3e} yield {Ir:.3e} | yield diff {Il-Ir:+.3e} = {100*(Il-Ir)/(I-br[1]):.0f}% of total gain; area diff {Al-Ar:+.2e}")
tab = LPTable(math.log(1e9), 0, 0, 0)
report('C5 random poly, C5 model', [int(x) for x in P5['f']], P5['skew'], lambda a, b, m=float(P5['m']): a - m * b, DickmanModel(tab, tab, math.log(1e9), math.log(1e9), P5['alpha_f'], P5['alpha_g']), 1e15)
p = parse_poly(RUN + POLY['c110'])
aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
models, _ = build_models('c110', aF, aG)
report('CADO c110, M2', p['c'], p['skew'], lambda a, b: float(p['Y1']) * a + float(p['Y0']) * b, models['M2'], 5.793e12)
