#!/usr/bin/env python3
"""Reproduce C5's 0.77 with the T4 polar code (Dickman, B=1e9, no LP, C5's random polynomial), check grid convergence."""
import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
P = json.load(open('/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5/poly.json'))
c = [int(x) for x in P['f']]; m = int(P['m']); s0 = P['skew']; lnB = math.log(1e9)
tab = LPTable(lnB, 0, 0, 0)
model = DickmanModel(tab, tab, lnB, lnB, P['alpha_f'], P['alpha_g'])
for dphi in [float(x) for x in sys.argv[1:]] or [0.004]:
    R = Rays(c, s0, dphi=dphi, Gfun=lambda a, b: a - float(m) * b)
    for S in (1e13, 1e15):
        rad, A, I, lam = R.level_set(S, model)
        br = R.best_rect(S, model)
        print(f"dphi={dphi} S={S:.0e}: level area {A:.3e} Y/area {I/A:.4e} ; best rect area {br[0]:.3e} Y/area {br[1]/br[0]:.4e} aspect {br[2]:.3f}; rect/level = {(br[1]/br[0])/(I/A):.4f}", flush=True)
