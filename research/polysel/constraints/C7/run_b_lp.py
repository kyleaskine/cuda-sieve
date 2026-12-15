import sys; sys.argv=['x','150','5']
import numpy as np
import model_b as m
d=5
for nm in [1.0,2.0]:
  for k in [(1.5,1.5)]:
    beta=0.1
    # calibrate kappa at sym with LP
    kap=0.0
    for it in range(6):
        r=m.opt(kap,sym=True,theta_fixed=1/(d+1),k=k,nlp=2,need_mult=nm)
        ratio=r['M']/r['S'] if kap>0 else 0
        kap=(beta*r['S']/((2*m.pi_(r['BF'])*nm)**2)) if kap==0 else kap*(beta/max(ratio,1e-9))
    r0=m.opt(kap,sym=True,theta_fixed=1/(d+1),k=k,nlp=2,need_mult=nm)
    r2=m.opt(kap,sym=False,theta_fixed=1/(d+1),k=k,nlp=2,need_mult=nm)
    print(f"2LP both sides k={k} need_mult={nm} beta=0.1")
    m.describe(" sym B",r0); m.describe(" asym B",r2); print("  gain",r0['T']/r2['T'])
