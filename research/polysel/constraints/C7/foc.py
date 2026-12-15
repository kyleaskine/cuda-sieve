import sys; sys.argv=['x','150','5']
import numpy as np, model_b as m, dick
d=5; th=1/6; L10=np.log(10)
# optimum from model_b beta=0.1: BF=1e10.11, BG=1e9.74, A=1e7.51  (rerun to get exact)
kap=2.401e-04
r=m.opt(kap,sym=False,theta_fixed=th)
lnBF,lnBG,lnA=np.log(r['BF']),np.log(r['BG']),np.log(r['A'])
print("optimum BF=1e%.3f BG=1e%.3f A=1e%.3f"%(lnBF/L10,lnBG/L10,lnA/L10))
def lnY(lbf,lbg): return np.log(m.Ybar(lnA,lbf,lbg,th))
h=1e-4
wF=(lnY(lnBF+h,lnBG)-lnY(lnBF-h,lnBG))/(2*h); wG=(lnY(lnBF,lnBG+h)-lnY(lnBF,lnBG-h))/(2*h)
PF,PG=m.pi_(np.exp(lnBF)),m.pi_(np.exp(lnBG)); Pi=PF+PG
print("omega_F=dlnY/dlnB_F=%.2f omega_G=%.2f ; phi_F=%.3f phi_G=%.3f"%(wF,wG,PF/Pi,PG/Pi))
print("FOC prediction BF/BG = (wF-phiF)/(wG-phiG) * (lnBF/lnBG)-corr ~ %.2f ; actual %.2f"%((wF-PF/Pi)/(wG-PG/Pi), np.exp(lnBF-lnBG)))
# lambda(u) for alpha-sensitivity: dlnY/dalpha_F = -dln rho/du /lnB
for u,lnB in [(4.3,np.log(2e6))]:
    lam=float(dick.rho(u-1)/(u*dick.rho(u))); print("lambda(%.1f)=%.2f ; dlnY/dalpha=%.3f per unit alpha at lnB=%.1f"%(u,lam,lam/lnB,lnB))
# edge values and Y at sym vs asym optimum
for tag,(a,b) in {"sym":(np.log(1e10),np.log(1e10)),"asym":(lnBF,lnBG)}.items():
    print(tag,"Ybar at its own area?",m.Ybar(lnA,a,b,th))
