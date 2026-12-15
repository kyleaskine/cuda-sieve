import math, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4lib import *
from t4_final import equal_yield_saving
P = json.load(open('/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5/poly.json'))
c = [int(x) for x in P['f']]; m = int(P['m']); lnB = math.log(1e9); tab = LPTable(lnB, 0, 0, 0)
model = DickmanModel(tab, tab, lnB, lnB, P['alpha_f'], P['alpha_g'])
R = Rays(c, P['skew'], dphi=0.004, Gfun=lambda a, b: a - float(m) * b)
S = 1e15
rad, A, I, lam = R.level_set(S, model); br = R.best_rect(S, model, span=3.0)
sav = equal_yield_saving(R, model, S, I)
# local slope of per-area yield vs S for the level set
rad2, A2, I2, _ = R.level_set(S * 1.5, model)
slope = math.log((I2 / A2) / (I / A)) / math.log(1.5)
print(f"C5 poly, C5 model, S=1e15: rect/level per area {(br[1]/br[0])/(I/A):.4f}; area saved at equal yield {100*sav:.1f}%; local slope d ln(Y/area)/d ln S = {slope:.3f}")
