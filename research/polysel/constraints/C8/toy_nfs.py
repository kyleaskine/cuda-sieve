"""Toy GNFS, degree 2, with ZERO polynomial search: f = x^2 + c, g = x - m, m = isqrt(N)-j (first j with c = N - m^2 squarefree, c = 1,2 mod 4).
Shows C8 (cheap search) is not needed for correctness: any pair satisfying C1-C7 factors N.  Chain: relations -> F2 kernel -> square in Z[alpha] -> X^2=Y^2 mod N -> gcd.
usage: python3 toy_nfs.py N B A Bb
"""
import sys, math, random
from math import isqrt, gcd
import sympy
from sympy import primerange, factorint


def squarefree(n):
    return all(e == 1 for e in factorint(n).values())


def main(N, B, A, Bb):
    j = 0
    while True:
        m = isqrt(N) - j
        c = N - m * m
        if c > 0 and c % 4 in (1, 2) and squarefree(c):
            break
        j += 1
    print("N=%d m=%d (j=%d) f = x^2 + %d, g = x - %d   (f(m) = N exactly)" % (N, m, j, c, m))
    primes = list(primerange(2, B + 1))
    cols = {"sign": 0}
    for p in primes:
        cols[("r", p)] = len(cols)
    roots = {}
    for p in primes:
        rs = [r for r in range(p) if (r * r + c) % p == 0]
        roots[p] = rs
        for r in rs:
            cols[("a", p, r)] = len(cols)
    # quadratic characters
    qs = []
    q = B + 1
    while len(qs) < 25:
        q = sympy.nextprime(q)
        rs = [r for r in range(q) if (r * r + c) % q == 0]
        if rs:
            qs.append((q, rs[0]))
    base = len(cols)
    ncols = base + len(qs)

    def factor_smooth(n):
        n = abs(n)
        e = {}
        for p in primes:
            while n % p == 0:
                n //= p
                e[p] = e.get(p, 0) + 1
        return e if n == 1 else None

    rels = []
    for b in range(1, Bb + 1):
        for a in range(-A, A + 1):
            if gcd(a, b) != 1:
                continue
            G = a - b * m
            F = a * a + c * b * b
            if G == 0:
                continue
            eg = factor_smooth(G)
            if eg is None:
                continue
            ef = factor_smooth(F)
            if ef is None:
                continue
            row = 0
            if G < 0:
                row ^= 1 << cols["sign"]
            for p, e in eg.items():
                if e & 1:
                    row ^= 1 << cols[("r", p)]
            for p, e in ef.items():
                if e & 1:
                    # prime ideal above p containing a - b*alpha: root r = a/b mod p (p does not divide b since gcd(a,b)=1 and p | F)
                    if b % p == 0:
                        r = None
                    else:
                        r = a * pow(b, -1, p) % p
                    if r not in roots[p]:
                        r = roots[p][0]  # ramified (single root) case
                    row ^= 1 << cols[("a", p, r)]
            for i, (q, s) in enumerate(qs):
                if pow((a - b * s) % q, (q - 1) // 2, q) == q - 1:
                    row ^= 1 << (base + i)
            rels.append((a, b, row))
    print("relations: %d, columns: %d" % (len(rels), ncols))
    # F2 elimination tracking combos
    piv = {}
    deps = []
    for idx, (a, b, row) in enumerate(rels):
        comb = 1 << idx
        r = row
        while r:
            h = r.bit_length() - 1
            if h in piv:
                pr, pc = piv[h]
                r ^= pr
                comb ^= pc
            else:
                piv[h] = (r, comb)
                break
        if r == 0:
            deps.append(comb)
    print("dependencies: %d" % len(deps))
    for comb in deps:
        sel = [(rels[i][0], rels[i][1]) for i in range(len(rels)) if comb >> i & 1]
        # product in Z[alpha], alpha^2 = -c : (u + v alpha)(a - b alpha) = (u a - c v b)... careful: (u+v al)(a-b al) = u a - u b al + v a al - v b al^2 = (u a + c v b) + (v a - u b) al
        u, v = 1, 0
        Gp = 1
        for a, b in sel:
            u, v = u * a + c * v * b, v * a - u * b
            Gp *= (a - b * m)
        if Gp < 0:
            continue
        Y = isqrt(Gp)
        if Y * Y != Gp:
            continue
        R2 = u * u + c * v * v
        R = isqrt(R2)
        if R * R != R2 or (u + R) % 2:
            continue
        x2 = (u + R) // 2
        x = isqrt(x2)
        if x * x != x2:
            continue
        if x == 0:
            continue
        if (2 * x) == 0 or v % (2 * x):
            continue
        y = v // (2 * x)
        if (x * x - c * y * y, 2 * x * y) != (u, v):
            continue
        X = (x + y * m) % N
        for s in (X - Y, X + Y):
            g = gcd(s % N, N)
            if 1 < g < N:
                print("dependency of size %d: square root in Z[alpha] found, gcd gives factor %d  (N/factor = %d)" % (len(sel), g, N // g))
                return g
    print("no factor from these dependencies")
    return None


if __name__ == "__main__":
    N, B, A, Bb = [int(t) for t in sys.argv[1:5]]
    main(N, B, A, Bb)
