#!/usr/bin/env python3
"""E4/E5: degree-5 example, optimal region (bathtub / level set of the smoothness density) vs rectangle vs ellipse.
Writes poly.json and prints results."""
import random, json, math, sys, time
import numpy as np, sympy
from e2_practical_model import lrho_v
random.seed(20261208)
def rp(d): return int(sympy.nextprime(random.randrange(10**(d-1), 10**d)))
p_, q_ = rp(50), rp(50); N = p_*q_; d = 5
print("N =", N, "\np =", p_, "\nq =", q_, flush=True)
def iroot(n, k):
    lo, hi = 0, 1 << (n.bit_length()//k + 2)
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid**k <= n: lo = mid
        else: hi = mid-1
    return lo
def expand(N, m, d):
    c = []; n = N
    for i in range(d):
        r = n % m
        if r > m//2: r -= m
        c.append(r); n = (n-r)//m
    c.append(n); return c
primes = [int(x) for x in sympy.primerange(2, 1500)]
def alpha_f(c):
    a = 0.0
    for pr in primes:
        xs = np.arange(pr, dtype=np.int64); v = np.zeros(pr, dtype=np.int64)
        for ci in reversed(c): v = (v*xs + (ci % pr)) % pr
        cnt = int((v == 0).sum())
        a += (1 - cnt*pr/(pr+1.0))*math.log(pr)/(pr-1)
    return a
alpha_g = sum((1 - pr/(pr+1.0))*math.log(pr)/(pr-1) for pr in primes)
LNB = math.log(1e9)
def Fth(c, th):
    ct, st = np.cos(th), np.sin(th)
    return sum(ci*ct**i*st**(d-i) for i, ci in enumerate(map(float, c)))
def E_skew(c, m, af, s, K=400):
    th = (np.arange(K)+0.5)*math.pi/K
    # ellipse of area 1 in skewed coords: a = sqrt(s)*x, b = y/sqrt(s), radius H=1e7
    H = 1e7
    x, y = H*np.cos(th), H*np.sin(th)
    a, b = math.sqrt(s)*x, y/math.sqrt(s)
    F = sum(float(ci)*a**i*b**(d-i) for i, ci in enumerate(c))
    G = a - float(m)*b
    uF = (np.log(np.abs(F)+1e-300)+af)/LNB; uG = (np.log(np.abs(G)+1e-300)+alpha_g)/LNB
    return float(np.mean(np.exp(lrho_v(uF)+lrho_v(uG))))
res = []
for c5 in range(1, 300):
    m0 = iroot(N//c5, d)
    for dm in (0, 1, 2):
        m = m0 + dm*104729
        c = expand(N, m, d)
        if abs(c[d]) > 3000: continue
        res.append((c, m))
print(len(res), "candidates", flush=True)
def size_score(c):
    best = 1e300
    for ls in range(-40, 120):
        s = math.exp(ls*0.2)
        v = sum((abs(ci)*s**(i-2.5))**2 for i, ci in enumerate(c))
        best = min(best, v**0.5)
    return best
res.sort(key=lambda t: size_score(t[0]))
best = None
for c, m in res[:30]:
    af = alpha_f(c)
    Es = [(E_skew(c, m, af, math.exp(ls*0.25)), math.exp(ls*0.25)) for ls in range(0, 60)]
    E, s = max(Es)
    print(f"c5={c[5]} lnm={math.log(m):.1f} alpha={af:.2f} bestE={E:.3e} skew={s:.1f}", flush=True)
    if best is None or E > best[0]: best = (E, s, c, m, af)
E, skew, c, m, af = best
assert sum(ci*m**i for i, ci in enumerate(c)) == N
json.dump({"N": str(N), "p": str(p_), "q": str(q_), "f": [str(x) for x in c], "m": str(m), "alpha_f": af, "alpha_g": alpha_g, "skew": skew, "E": E, "lnB": LNB}, open("poly.json", "w"))
print("chosen f =", c, "m =", m, "alpha_f=%.3f alpha_g=%.3f skew=%.2f E=%.3e" % (af, alpha_g, skew, E), flush=True)
