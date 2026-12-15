"""Attempt: F smooth (B_F), G arbitrary (no bound). Every prime dividing G to an odd power is a column. Singleton pruning:
a relation containing a prime with odd exponent that no other kept relation has with odd exponent can never be in a dependency.
Measures how many F-smooth pairs survive vs the number of columns, as the bound B_G for 'free' primes is varied.
toy N from toy_nfs.py seed 1 (13 digits)."""
import sys, math
import numpy as np
from sympy import primerange, factorint, sqrt_mod
from collections import defaultdict
N=6699762100709; m=2588390; D=691391; A=int(sys.argv[1]); BF=int(sys.argv[2])
algF=[]
for pr in primerange(2,BF+1):
    if D%pr==0: algF.append((pr,0))
    elif pr>2 and pow(D%pr,(pr-1)//2,pr)==1:
        r=sqrt_mod(D%pr,pr); algF += [(pr,r),(pr,pr-r)]
rels=[]
for b in range(1,A+1):
    a=np.arange(-A,A+1,dtype=np.int64); ok=np.gcd(a,b)==1
    rf=np.abs(a*a-D*b*b)
    for pr,r in algF:
        for i in np.nonzero(((a-r*b)%pr)==0)[0]:
            while rf[i]%pr==0: rf[i]//=pr
    for i in np.nonzero(ok&(rf==1))[0]: rels.append((int(a[i]),b))
print("F-smooth pairs:",len(rels),"; algebraic columns ~",len(algF)+15)
gf=[]
for (a,b) in rels:
    fac=factorint(abs(a-b*m)); gf.append({p for p,e in fac.items() if e&1})
for BG in [100,1000,10000,100000,10**9]:
    keep=set(range(len(rels)))
    cnt=defaultdict(int)
    for i in keep:
        for p in gf[i]:
            if p>BG: cnt[p]+=1
    changed=True
    while changed:
        changed=False
        for i in list(keep):
            if any(cnt[p]==1 for p in gf[i] if p>BG):
                keep.discard(i); changed=True
                for p in gf[i]:
                    if p>BG: cnt[p]-=1
    cols=len({p for i in keep for p in gf[i] if p>BG})+len([1 for p in primerange(2,BG+1)])+len(algF)
    print(f"free primes <= {BG}: survivors {len(keep)} of {len(rels)}; large-prime columns among survivors {len({p for i in keep for p in gf[i] if p>BG})}; total columns ~{cols}; survivors > columns? {len(keep)>cols}")
