import toy_mnfs, random, sys
from sympy import nextprime
rng=random.Random(5)
res=[]
for trial in range(4):
    p=nextprime(rng.randint(15000,30000)); q=nextprime(rng.randint(30000,45000)); N=p*q
    for k,mode in ((1,'distinct'),(3,'shared'),(4,'distinct')):
        g=toy_mnfs.run(N,k,mode,seed=trial,verbose=False)
        res.append((N,p,q,k,mode,g)); print(N,(p,q),k,mode,'->',g,'OK' if g in (p,q) else 'FAIL',flush=True)
