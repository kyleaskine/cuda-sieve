import numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(2)
def run(kfix):
    best=None
    for t in range(150):
        x0=np.array([rng.uniform(.5,1.2),rng.uniform(.5,1.2),rng.uniform(.5,1.2),rng.uniform(1,1.8),1.9])
        def rel(x):
            a,br,ba,d,z=x; k=kfix
            return 2*a-1/(3*d*br)-(d*a+1/d)/(3*ba)+k-max(br,k+ba)
        cons=[{'type':'ineq','fun':rel},{'type':'ineq','fun':lambda x:x[4]-2*x[0]},
              {'type':'ineq','fun':lambda x:x[4]-(2*x[0]-1/(3*x[3]*x[1])+kfix)},
              {'type':'ineq','fun':lambda x:x[4]-2*x[1]},{'type':'ineq','fun':lambda x:x[4]-2*(kfix+x[2])}]
        r=minimize(lambda x:x[4],x0,constraints=cons,bounds=[(.05,3)]*3+[(.3,4),(0,10)],method='SLSQP',options={'maxiter':400,'ftol':1e-12})
        if r.success and rel(r.x)>-1e-7 and (best is None or r.fun<best.fun): best=r
    return best
for k in (0,0.05,0.1,0.125,0.15,0.2,0.3,0.5):
    r=run(k); print(k, r.fun if r else None, None if r is None else np.round(r.x,3))
