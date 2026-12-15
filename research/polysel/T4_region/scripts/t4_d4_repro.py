#!/usr/bin/env python3
"""Reproduce D4's 0.97 with the T4 polar code (Silverman model, SNFS polys), then swap pieces (2x2: polynomial x yield function).
Usage: python3 -B t4_d4_repro.py   (needs t4lib.py in the same directory)"""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *

k = 1.0e6
L = math.log(k * math.log(k))


def run(label, c, lnM, dphi=0.004, A0=2.0e7, B0=2.0e6):
    sil = SilvermanModel(L)
    M = math.exp(lnM)
    R = Rays(c, 1.0, dphi=dphi, amax_over_b=1e11, Gfun=lambda a, b: b * M)
    # target yield: rectangle |a|<=A0, 1<=b<=B0 (skew 1 -> X=A0, Y=B0)
    A, I = R.region(R.rect_rad(A0, B0), sil, nq=200)
    print(f"{label}: reference rectangle area {A:.3e} yield {I:.4e} per area {I/A:.4e}")
    # best rectangle at the same yield: scan S, find min area with yield >= I
    def best_at(S):
        return R.best_rect(S, sil)
    lo, hi = math.log(A / 2), math.log(A * 2)
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        b = best_at(math.exp(mid))
        if b[1] < I: lo = mid
        else: hi = mid
    b = best_at(math.exp(0.5 * (lo + hi)))
    print(f"   best rectangle at equal yield: area {b[0]:.4e} aspect(X/Y) {b[2]:.3g} -> A={math.sqrt(b[0]/2*b[2]):.3e} B={math.sqrt(b[0]/2/b[2]):.3e}")
    # level set at equal yield
    lo, hi = math.log(A / 2), math.log(A * 1.2)
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        rad, a2, i2, lam = R.level_set(math.exp(mid), sil)
        if i2 < I: lo = mid
        else: hi = mid
    rad, a2, i2, lam = R.level_set(math.exp(0.5 * (lo + hi)), sil)
    print(f"   level set at equal yield: area {a2:.4e} yield {i2:.4e}; area ratio level/best-rect = {a2/b[0]:.4f}")
    # equal-area view
    S = b[0]
    rad, a3, i3, _ = R.level_set(S, sil)
    bb = best_at(S)
    print(f"   equal area S={S:.3e}: per-area yield level {i3/a3:.4e} rect {bb[1]/bb[0]:.4e}  rect/level = {(bb[1]/bb[0])/(i3/a3):.4f}")
    return a2 / b[0]


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('both', 'a'):
        run("f=4x^5+1, M=2^123", [1, 0, 0, 0, 0, 4], 123 * math.log(2))
    if which in ('both', 'b'):
        run("f=x^5+2, M=2^124", [2, 0, 0, 0, 0, 1], 124 * math.log(2))
