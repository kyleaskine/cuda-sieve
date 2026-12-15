#!/usr/bin/env python3
"""Build a degree-5 example: random 100-digit composite (two random 50-digit primes, generated here), choose f,g by a
crude search over small leading coefficient c5, signed base-m digits; rank by a quick Dickman E.  Writes poly.json."""
import random, json, math, sys
import sympy
random.seed(20261208)
def rp(d):
    return sympy.nextprime(random.randrange(10**(d-1), 10**d))
p, q = rp(50), rp(50)
N = p*q
print("N =", N, "\np =", p, "\nq =", q)
d = 5
def iroot(n, k):
    lo, hi = 0, 1 << (n.bit_length()//k + 2)
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid**k <= n: lo = mid
        else: hi = mid-1
    return lo
def expand(N, m, d):
    """signed digits base m: N = sum c_i m^i, |c_i|<=m/2"""
    c = []
    n = N
    for i in range(d):
        r = n % m
        if r > m//2: r -= m
        c.append(r); n = (n - r)//m
    c.append(n)  # c_d
    return c
cands = []
primes = list(sympy.primerange(2, 3000))
def alpha_f(c):
    # Murphy alpha with q_p = number of distinct roots mod p (naive for p | disc / lc)
    import numpy as np
    a = 0.0
    for pr in primes:
        cc = [x % pr for x in c]
        # roots mod pr by brute force for small pr, otherwise use sympy
        if pr < 60:
            cnt = sum(1 for x in range(pr) if sum(cc[i]*pow(x, i, pr) for i in range(len(cc))) % pr == 0)
        else:
            cnt = len(sympy.polys.galoistools.gf_factor_sqf(list(reversed(cc)), pr, sympy.ZZ)[1]) if False else None
            if cnt is None:
                # count linear factors via gcd with x^p - x
                from sympy import Poly, symbols, GF
                x = symbols('x')
                P = Poly(list(reversed(cc)), x, modulus=pr)
                if P.is_zero: cnt = pr
                else:
                    g = sympy.gcd(P, Poly(x**pr - x, x, modulus=pr))
                    cnt = g.degree()
        a += (1 - cnt*pr/(pr+1)) * math.log(pr)/(pr-1)
    return a
res = []
for c5 in range(1, 400):
    m0 = iroot(N//c5, d)
    for dm in range(0, 3):
        m = m0 + dm*7919
        c = expand(N, m, d)
        if c[d] != c5 and abs(c[d]) > 5000: continue
        res.append((c, m))
print(len(res), "candidate (f,m)")
# rough size score: sum |c_i| * s^(i - d/2)  at skew s=1 -> use L2 of coefficients after best skew
def size_score(c):
    best = 1e300
    for ls in range(-40, 80):
        s = math.exp(ls*0.2)
        v = 0
        for i, ci in enumerate(c):
            v += (abs(ci) * s**(i - 2.5))**2
        best = min(best, v**0.5)
    return best
res.sort(key=lambda t: size_score(t[0]))
top = res[:25]
best = None
for c, m in top:
    a = alpha_f(c)
    sc = math.log(size_score(c)) + a
    print(f"c5={c[5]} m=10^{math.log10(m):.2f} lnsize={math.log(size_score(c)):.2f} alpha={a:.2f}")
    if best is None or sc < best[0]: best = (sc, c, m, a)
sc, c, m, a = best
assert sum(ci*m**i for i, ci in enumerate(c)) == N
json.dump({"N": str(N), "p": str(p), "q": str(q), "f": [str(x) for x in c], "m": str(m), "alpha_f": a}, open("poly.json", "w"))
print("chosen:", c, m, a)
