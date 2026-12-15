# Asymptotic exponent optimisation for NFS (k=1) and MNFS (k = L[1/3,kappa] algebraic polys sharing the rational side).
import numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(1)
def opt(multi, free_stage1=False):
    best=None
    for t in range(300):
        x0=np.array([rng.uniform(.3,1.5),rng.uniform(.3,1.5),rng.uniform(.3,1.5),rng.uniform(0,1) if multi else 0,rng.uniform(.8,2.5),0.0])
        # vars: alpha, beta_r, beta_a, kappa, delta, z (cost)
        def cons_rel(x):
            a,br,ba,k,d,z=x
            R=2*a-1/(3*d*br)-(d*a+1/d)/(3*ba)+k
            C=np.maximum(br,k+ba)
            return R-C
        cons=[{'type':'ineq','fun':cons_rel},
              {'type':'ineq','fun':lambda x: x[5]-2*x[0]},
              {'type':'ineq','fun':lambda x: x[5]-(2*x[0]-1/(3*x[4]*x[1])+x[3])},
              {'type':'ineq','fun':lambda x: x[5]-2*x[1]},
              {'type':'ineq','fun':lambda x: x[5]-2*(x[3]+x[2])}]
        bnds=[(.05,3),(.05,3),(.05,3),(0,3) if multi else (0,0),(.3,4),(0,10)]
        if not multi:
            cons.append({'type':'eq','fun':lambda x:x[1]-x[2]})
        r=minimize(lambda x:x[5],x0,constraints=cons,bounds=bnds,method='SLSQP',options={'maxiter':500,'ftol':1e-12})
        if r.success and cons_rel(r.x)>-1e-7 and (best is None or r.fun<best.fun): best=r
    return best
for multi in (False,True):
    r=opt(multi); print('multi' if multi else 'single', r.fun/2, r.x)
print('Coppersmith/Pierrot closed form', (2*(46+13*13**.5)/27)**(1/3), (64/9)**(1/3))
