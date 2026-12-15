#!/usr/bin/env python3
"""Pre-registered question: CADO polynomials at c100/c110/c120/c135, own alpha, driver-row bounds.
(a) best skewed rectangle vs (b) best superlevel set at equal area, models M0 (B=lim, no LP), M1 (B=2^lpb, no LP), M2 (B=lim, 2 LP up to 2^lpb, cofactor<=2^mfb).
Usage: python3 -B t4_final.py <label> [dphi]"""
import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
RUN = '/home/harryw/cuda-sieve-experimental/third_party/work/polysel/runs/'
# gpunfs.py _ROWS: d, rlim, alim, lpbr, lpba, mfbr, mfba, target raw relations
ROW = {'c100': (650000, 800000, 25, 26, 48, 51, 5200000), 'c110': (1300000, 2000000, 26, 27, 50, 52, 10000000),
       'c120': (2500000, 3400000, 27, 28, 52, 54, 16500000), 'c135': (9000000, 12000000, 29, 30, 55, 58, 51000000)}
POLY = {'c100': 'c100_x3_w0/cado/nfs.poly', 'c110': 'c110_x3_w0/cado/nfs.poly', 'c120': 'c120_x1_w0/cado/nfs.poly', 'c135': 'c135_x1_w1/cado/nfs.poly'}
COPRIME = 6 / math.pi ** 2

def build_models(label, aF, aG):
    rlim, alim, lpbr, lpba, mfbr, mfba, target = ROW[label]
    lnA, lnR = math.log(alim), math.log(rlim)
    M0 = DickmanModel(LPTable(lnA, 0, 0, 0), LPTable(lnR, 0, 0, 0), lnA, lnR, aF, aG)
    M1 = DickmanModel(LPTable(lnA * 0 + lpba * math.log(2), 0, 0, 0), LPTable(lpbr * math.log(2), 0, 0, 0), lpba * math.log(2), lpbr * math.log(2), aF, aG)
    M2 = DickmanModel(LPTable(lnA, lpba, mfba, 2), LPTable(lnR, lpbr, mfbr, 2), lnA, lnR, aF, aG)
    return {'M0': M0, 'M1': M1, 'M2': M2}, target

def solve_S_for_count(R, model, target):
    lo, hi = math.log(1e9), math.log(1e22)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        b = R.best_rect(math.exp(mid), model, span=3.0)
        if COPRIME * b[1] < target: lo = mid
        else: hi = mid
    return math.exp(0.5 * (lo + hi))

def equal_yield_saving(R, model, S, Ylevel):
    """area S' of the best rectangle that reaches the yield of the level set of area S: saving = 1 - S/S'"""
    lo, hi = math.log(S), math.log(S * 3)
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        b = R.best_rect(math.exp(mid), model, span=3.0)
        if b[1] < Ylevel: lo = mid
        else: hi = mid
    return 1 - S / math.exp(0.5 * (lo + hi))

if __name__ == '__main__':
    label = sys.argv[1]
    dphi = float(sys.argv[2]) if len(sys.argv) > 2 else 0.004
    p = parse_poly(RUN + POLY[label])
    aF, aFp = alpha_poly(p['c'], 2000)
    aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
    print(f"{label}: skew {p['skew']:.1f} alpha_F {aF:.3f} (proj {aFp:.3f}) alpha_G {aG:.3f}; row {ROW[label]}", flush=True)
    R = Rays(p['c'], p['skew'], dphi=dphi, Gfun=lambda a, b: float(p['Y1']) * a + float(p['Y0']) * b)
    models, target = build_models(label, aF, aG)
    S0 = solve_S_for_count(R, models['M2'], target)
    print(f"  M2 calibration: plain-region area S0 = {S0:.3e} gives {target:.2e} relations (0.608 x integral of D, best rectangle)", flush=True)
    for mn in ('M2', 'M0', 'M1'):
        for fac in (0.1, 1.0, 10.0):
            S = S0 * fac
            rad, A, I, lam = R.level_set(S, models[mn])
            br = R.best_rect(S, models[mn], span=3.0)
            r = (br[1] / br[0]) / (I / A)
            sav = equal_yield_saving(R, models[mn], S, I) if fac == 1.0 else float('nan')
            print(f"  {mn} S={fac:g}*S0: level Y/area {I/A:.4e}  best-rect Y/area {br[1]/br[0]:.4e} (aspect X/Y {br[2]:.3g})  rect/level {r:.4f}  level gain {100*(1/r-1):.1f}%  area saved at equal yield {100*sav:.1f}%", flush=True)
