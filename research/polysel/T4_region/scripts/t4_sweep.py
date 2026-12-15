#!/usr/bin/env python3
"""Sweep rect/level (model M2, driver-row bounds, S0 of the label from its CADO poly) over all real polynomials under runs/ for c100..c135,
plus C5's random polynomial under the c100 row. Also coefficient balance and root-scale statistics. Appends to raw/sweep.tsv (resumable)."""
import math, sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4_final import ROW, POLY, RUN, build_models, solve_S_for_count
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'raw', 'sweep.tsv')
def stats(c, skew):
    d = len(c) - 1
    sc = [abs(ci) * skew ** i for i, ci in enumerate(c)]       # scaled coefficient size
    mid = sorted(sc)
    bal = math.log10(max(sc[1:d]) / min(sc[1:d]))                   # spread of the middle coefficients (decades)
    cs = [float(ci) * skew ** i for i, ci in enumerate(c)]
    rt = np.roots(cs[::-1])                                           # roots in units of the skew
    rr = [(abs(r), abs(r.imag) < 1e-9 * abs(r) + 1e-30) for r in rt]
    real = sorted(abs(r.real) for r in rt if abs(r.imag) < 1e-7 * abs(r))
    lr = [abs(math.log10(abs(r))) for r in rt]
    return bal, max(lr), len(real)
done = set()
if os.path.exists(OUT):
    done = {l.split('\t')[0] for l in open(OUT)}
todo = []
for f in sorted(glob.glob(RUN + '*/*/nfs.poly') + glob.glob(RUN + '*/nfs.poly') + glob.glob(RUN + '*/*/best.poly') + glob.glob(RUN + '*/best.poly')):
    todo.append(f)
S0 = {}
for lab in ('c100', 'c110', 'c120', 'c135'):
    p = parse_poly(RUN + POLY[lab]); aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
    R = Rays(p['c'], p['skew'], Gfun=lambda a, b, p=p: float(p['Y1']) * a + float(p['Y0']) * b)
    models, target = build_models(lab, aF, aG)
    S0[lab] = solve_S_for_count(R, models['M2'], target)
print('S0', S0, flush=True)
with open(OUT, 'a') as out:
    for f in todo:
        key = os.path.relpath(f, RUN)
        if key in done: continue
        p = parse_poly(f)
        dig = len(str(p['n']))
        lab = {100: 'c100', 110: 'c110', 120: 'c120', 135: 'c135'}.get(dig)
        if lab is None: continue
        aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
        R = Rays(p['c'], p['skew'], Gfun=lambda a, b, p=p: float(p['Y1']) * a + float(p['Y0']) * b)
        models, target = build_models(lab, aF, aG)
        S = S0[lab]
        rad, A, I, lam = R.level_set(S, models['M2'])
        br = R.best_rect(S, models['M2'], span=4.0)
        r = (br[1] / br[0]) / (I / A)
        bal, mxr, nreal = stats(p['c'], p['skew'])
        line = f"{key}\t{lab}\t{p['skew']:.4g}\t{aF:.2f}\t{bal:.2f}\t{mxr:.2f}\t{nreal}\t{r:.4f}\t{br[2]:.3g}"
        print(line, flush=True); out.write(line + '\n'); out.flush()
