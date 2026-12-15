#!/usr/bin/env python3
"""E6: GF(2) rank of the (integer-valuation) relation matrix, D=22 d=3 example, t=2.
Columns: [-1 sign F-side? no: sign of F and sign of G], primes<=B on F-side (norm), primes<=B on G-side.
Rows: all doubly 3000-smooth pairs (a,b), b>=1, |a|<=1000 (coprime or not).
Compare rank(coprime rows) / rank(all rows) / rank(coprime + rows of (p,0), p<=B, and (1,0))."""
import sys, math, re
import sympy
src=open('e3_D22_d3.c').read()
C=[int(x) for x in re.search(r'C\[\d+\] = \{([^}]*)\}',src).group(1).replace('LL','').split(',')]
M=int(re.search(r'M = (\d+)LL',src).group(1)); d=3; B=3000
primes=list(sympy.primerange(2,B+1)); idx={p:i for i,p in enumerate(primes)}
nP=len(primes)
def F(a,b): return sum(C[i]*a**i*b**(d-i) for i in range(d+1))
def row(a,b):
    f=F(a,b); g=a-b*M
    r=0
    # columns: 0: sign F, 1: sign G, 2..: F primes, then G primes
    if f<0: r|=1
    if g<0: r|=2
    for val,off in ((abs(f),2),(abs(g),2+nP)):
        for p,e in sympy.factorint(val).items():
            if e&1: r|=1<<(off+idx[p])
    return r
def rank(rows):
    basis={}
    for r in rows:
        while r:
            h=r.bit_length()-1
            if h in basis: r^=basis[h]
            else: basis[h]=r; break
    return len(basis)
pairs=[tuple(map(int,l.split()))[:2] for l in open('pairs_D22_d3_t2.txt')]
cop=[(a,b) for a,b in pairs if math.gcd(a,b)==1]; non=[(a,b) for a,b in pairs if math.gcd(a,b)>1]
print("smooth pairs:",len(pairs),"coprime:",len(cop),"non-coprime:",len(non))
rc=[row(a,b) for a,b in cop]; rn=[row(a,b) for a,b in non]
# pure rows: (p,0): F(p,0)=C[3]p^3 , G=p ; also (1,0)
def rowfromvals(f,g):
    r=0
    if f<0: r|=1
    if g<0: r|=2
    for val,off in ((abs(f),2),(abs(g),2+nP)):
        for p,e in sympy.factorint(val).items():
            if e&1: r|=1<<(off+idx[p])
    return r
pure=[((d&1)<<(2+idx[p])) | (1<<(2+nP+idx[p])) for p in primes]   # D_p = (d mod 2) e_p^F + e_p^G  (c_d-free part of row(p,0)+row(1,0))
print("rank(coprime)                       =",rank(rc))
print("rank(coprime + noncoprime)          =",rank(rc+rn))
print("rank(coprime + D_p, p<=B)           =",rank(rc+pure))
print("rank(coprime + noncoprime + D_p)    =",rank(rc+rn+pure))
print("rank(D_p alone) =",rank(pure), "; number of primes <=B:",nP)
# how many D_p are actually needed: those p dividing some gcd
need=set()
for a,b in non: need|=set(sympy.factorint(math.gcd(a,b)).keys())
print("distinct primes dividing some gcd among the non-coprime smooth pairs:",len(need))
pure_need=[((d&1)<<(2+idx[p])) | (1<<(2+nP+idx[p])) for p in need]
print("rank(coprime + noncoprime) - rank(coprime) =",rank(rc+rn)-rank(rc)," <= #needed D_p =",len(need))
print("rank(coprime + D_p for p in gcds) =",rank(rc+pure_need))
