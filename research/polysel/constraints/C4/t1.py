import sys; sys.path.insert(0,'.')
from lib import *
d=4
N,p,q=genN(133,1)   # ~80 digits
print(len(str(N)))
m=iroot(N,d)
a,b=m,1
rows=lattice_basis(a,b,N,d)
out,Mi=svp_exact(rows,d,1,1)
print(len(out), out[0][1], [int(math.log10(abs(x))) if x else 0 for x in out[0][1]])
v=out[0][1]
print(sum(v[i]*a**i for i in range(d+1))%N)
print(math.log10(N)/(d+1), lognorm(v,1.0)/math.log(10))
