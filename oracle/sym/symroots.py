#!/usr/bin/env python3
"""Emit "q rho" special-q selections for a job file: the roots of f mod q.

Separate from symcheck.c on purpose -- root finding is exact integer work that
Python does in a few lines, and keeping it out of the C driver means the driver
tests qlat_build and nothing else.

usage: symroots.py <job> <qmin> <qmax> [stride]
"""
import sys, random

def load(path):
    c, skew = {}, None
    for ln in open(path):
        ln = ln.split('#')[0].strip()
        if not ln or ':' not in ln: continue
        k, v = ln.split(':', 1); k = k.strip(); v = v.strip()
        if k == 'skew': skew = float(v)
        elif len(k) == 2 and k[0] == 'c' and k[1].isdigit(): c[int(k[1])] = int(v)
    d = max(k for k in c if c[k] != 0)
    return [c.get(k, 0) for k in range(d + 1)], skew

def primes(lo, hi):
    s = bytearray([1]) * (hi - lo + 1)
    i = 2
    while i * i <= hi:
        st = max(i * i, ((lo + i - 1) // i) * i)
        for j in range(st, hi + 1, i): s[j - lo] = 0
        i += 1
    return [lo + i for i, v in enumerate(s) if v and lo + i >= 2]

# ---- polynomials over F_q, as coefficient lists, low index = low degree ----
def pnorm(a, q):
    a = [x % q for x in a]
    while a and a[-1] == 0: a.pop()
    return a

def pmul(a, b, q):
    if not a or not b: return []
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b): r[i + j] = (r[i + j] + x * y) % q
    return pnorm(r, q)

def pmod(a, m, q):
    a = a[:]; dm = len(m) - 1; inv = pow(m[-1], q - 2, q)
    while len(a) - 1 >= dm and a:
        if a[-1] == 0: a.pop(); continue
        f = a[-1] * inv % q; sh = len(a) - 1 - dm
        for i, x in enumerate(m): a[sh + i] = (a[sh + i] - f * x) % q
        while a and a[-1] == 0: a.pop()
    return a

def pgcd(a, b, q):
    a, b = pnorm(a, q), pnorm(b, q)
    while b: a, b = b, pmod(a, b, q)
    if a:
        inv = pow(a[-1], q - 2, q); a = [x * inv % q for x in a]
    return a

def ppowmod(base, e, m, q):
    r, b = [1], pmod(base, m, q)
    while e:
        if e & 1: r = pmod(pmul(r, b, q), m, q)
        b = pmod(pmul(b, b, q), m, q); e >>= 1
    return r

def psub(a, b, q):
    n = max(len(a), len(b))
    return pnorm([(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)
                  for i in range(n)], q)

def pdiv(a, b, q):
    """Exact quotient a / b, b monic-able."""
    a = a[:]; db = len(b) - 1; inv = pow(b[-1], q - 2, q)
    out = [0] * max(0, len(a) - db)
    while len(a) - 1 >= db and a:
        if a[-1] == 0: a.pop(); continue
        f = a[-1] * inv % q; sh = len(a) - 1 - db; out[sh] = f
        for i, x in enumerate(b): a[sh + i] = (a[sh + i] - f * x) % q
        while a and a[-1] == 0: a.pop()
    return pnorm(out, q)

def roots(c, q):
    """All r in F_q with f(r) = 0, by gcd(x^q - x, f) then Cantor-Zassenhaus."""
    f = pnorm(c, q)
    if len(f) - 1 < 1: return []
    if q < 64:                                   # brute force is cheaper
        return [r for r in range(q)
                if sum(x * pow(r, i, q) for i, x in enumerate(f)) % q == 0]
    g = pgcd(psub(ppowmod([0, 1], q, f, q), [0, 1], q), f, q)
    out = []
    def split(h):
        dh = len(h) - 1
        if dh < 1: return
        if dh == 1:
            out.append((-h[0]) * pow(h[1], q - 2, q) % q); return
        while True:
            t = ppowmod([random.randrange(q), 1], (q - 1) // 2, h, q)
            u = pgcd(psub(t, [1], q), h, q)
            if 0 < len(u) - 1 < dh:
                split(u); split(pdiv(h, u, q)); return
    split(g)
    return sorted(set(out))

def main():
    job, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    c, _ = load(job)
    random.seed(1)
    n = 0
    for i, q in enumerate(primes(lo, hi)):
        if i % stride: continue
        if c[-1] % q == 0: continue          # projective; not a (q,rho) pair
        for r in roots(c, q):
            print(q, r); n += 1
    print("# %d pairs" % n, file=sys.stderr)

main()
