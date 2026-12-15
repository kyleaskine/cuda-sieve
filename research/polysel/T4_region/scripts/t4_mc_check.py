#!/usr/bin/env python3
"""Independent Monte-Carlo check of rect/level for CADO c110 (M2, S0): uniform samples in a box of the skewed plane, no polar grid.
level set threshold from a histogram of ln D over the samples (bathtub), rectangle = best aspect from a coarse scan on the same samples."""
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
# box from the polar level set (so the box contains it)
R = Rays(p['c'], p['skew'], dphi=0.004, Gfun=lambda a, b: y1 * a + y0 * b)
rad, A, I, lam = R.level_set(S0, model)
xm = float(np.max(rad * np.abs(np.tanh(R.phi)))) * 1.05; ym = float(np.max(rad / np.cosh(R.phi))) * 1.05
Abox = 2 * xm * ym
print(f"{label}: S0={S0:.3e}; box x<={xm:.3e} y<={ym:.3e} area {Abox:.3e} = {Abox/S0:.1f} x S0; polar: level Y/area {I/A:.4e}")
rng = np.random.default_rng(12345)
NB = 4000
edges = np.linspace(-300, 0.0, NB + 1)
cnt = np.zeros(NB); sm = np.zeros(NB)
# rectangles to test: aspects exp(k), area S0 (two-sided in x, 0<y<=Y) ; yield sums accumulated per aspect
ks = np.linspace(-1.0, 1.0, 21); rsum = np.zeros(len(ks)); rcnt = np.zeros(len(ks))
RX = [math.exp(k) * math.sqrt(S0 / (2 * math.exp(k))) for k in ks]; RY = [math.sqrt(S0 / (2 * math.exp(k))) for k in ks]
Ntot = 0
for it in range(40):
    n = 2_000_000
    x = rng.uniform(-xm, xm, n); y = rng.uniform(sq, ym, n)     # b >= 1  <=> y >= sq
    a, b = sq * x, y / sq
    F = sum(ci * a ** i * b ** (5 - i) for i, ci in enumerate(c)); G = y1 * a + y0 * b
    lD = model.lnD(np.log(np.abs(F) + 1e-300), np.log(np.abs(G) + 1e-300))
    D = np.exp(lD)
    idx = np.clip(((lD + 300) / 300 * NB).astype(int), 0, NB - 1)
    cnt += np.bincount(idx, minlength=NB); sm += np.bincount(idx, weights=D, minlength=NB)
    Ntot += n
    for j in range(len(ks)):
        m = (np.abs(x) <= RX[j]) & (y <= RY[j]); rsum[j] += D[m].sum(); rcnt[j] += m.sum()
Abox_eff = 2 * xm * (ym - sq)
# level set: take bins from the top until area reaches S0
order = np.arange(NB)[::-1]
ca = np.cumsum(cnt[order]) / Ntot * Abox_eff; cs = np.cumsum(sm[order]) / Ntot * Abox_eff
j = int(np.searchsorted(ca, S0)); lev_Y = cs[j] * (S0 / ca[j])
print(f"MC level set: area {ca[j]:.3e}, yield/area {lev_Y/S0:.4e}")
for jj in range(len(ks)):
    ar = rcnt[jj] / Ntot * Abox_eff
    if jj % 4 == 0 or True:
        pass
ra = np.array([rcnt[jj] / Ntot * Abox_eff for jj in range(len(ks))]); ry = np.array([rsum[jj] / Ntot * Abox_eff for jj in range(len(ks))])
jb = int(np.argmax(ry / ra))
print(f"MC best rectangle (aspect X/Y {math.exp(ks[jb]):.3g}): area {ra[jb]:.3e} yield/area {ry[jb]/ra[jb]:.4e}; ratio rect/level = {(ry[jb]/ra[jb])/(lev_Y/S0):.4f}   (polar code: {(R.best_rect(S0, model, span=4.0)[1]/R.best_rect(S0, model, span=4.0)[0])/(I/A):.4f})")
