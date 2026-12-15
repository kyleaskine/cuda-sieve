import sys; sys.path.insert(0,'.')
from lib import *
d=4
N,p,q=genN(133,3)
m=iroot(N,d+1)
for P,Q in ((1,1),(1,16),(16,1),(3,7)):
    ph,f,c=best_f(m,1,N,d,P,Q,cmax=5)
    print(P,Q,ph/check_phi(f,d,P,Q))
