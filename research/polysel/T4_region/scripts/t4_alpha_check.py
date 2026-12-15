#!/usr/bin/env python3
"""Sanity of own alpha + rho code: own Murphy E vs the MurphyE printed in the CADO poly file, and own alpha vs CADO's printed alpha."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
RUN = '/home/harryw/cuda-sieve-experimental/third_party/work/polysel/runs/'
def murphy(p, Bf, Bg, area, aF, aG, K=1000):
    th = (np.arange(K) + 0.5) * math.pi / K
    xm, ym = math.sqrt(area * p['skew']), math.sqrt(area / p['skew'])
    a, b = xm * np.cos(th), ym * np.sin(th)
    F = sum(float(ci) * a ** i * b ** (p['deg'] - i) for i, ci in enumerate(p['c']))
    G = float(p['Y1']) * a + float(p['Y0']) * b
    uF = (np.log(np.abs(F)) + aF) / math.log(Bf)
    uG = (np.log(np.abs(G)) + aG) / math.log(Bg)
    return float(np.mean(rho(uF) * rho(uG)))
if __name__ == '__main__':
    for path, Bf, Bg, area in (('c110_x3_w0/cado/nfs.poly', 1.342e8, 6.711e7, 2.013e12),):
        p = parse_poly(RUN + path)
        print(path, 'header:', open(RUN + path).readline().strip(), ' CADO log prints for this poly: alpha -6.13 (proj -1.93)')
        for pmax in (200, 2000):
            aF, aFp = alpha_poly(p['c'], pmax)
            aG, _ = alpha_poly([p['Y0'], p['Y1']], pmax)
            print(f"  pmax={pmax}: alpha_F {aF:.3f} (projective part {aFp:.3f}) alpha_G {aG:.3f}")
        aF, aFp = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
        print(f"  E(own alpha_F {aF:.2f}, alpha_G {aG:.2f}) = {murphy(p, Bf, Bg, area, aF, aG):.3e};  alphaG=0: {murphy(p, Bf, Bg, area, aF, 0.0):.3e}; alpha_F-proj: {murphy(p, Bf, Bg, area, aF-aFp, aG):.3e}")
