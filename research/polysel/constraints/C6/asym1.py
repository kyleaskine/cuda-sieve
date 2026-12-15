import numpy as np
from scipy.optimize import brentq, minimize_scalar
# single: choose delta, beta; alpha solves 2a-(d a+2/d)/(3b)=b ; cost = max(2a,2b)
def cost(p):
    d,b=p
    a=(b+2/(3*d*b))/(2-d/(3*b))
    return max(2*a,2*b) if 2-d/(3*b)>0 else 99
best=min(((cost((d,b)),d,b) for d in np.linspace(.8,2.2,281) for b in np.linspace(.5,1.5,501)))
print(best)
