#!/usr/bin/env python3
"""(c) linear g = b1 x - b0 with LARGE leading coefficient b1: what does the lattice give for f?  d=4, N ~ 61 digits.
For each scale 10^k of (b1,b0): sample M random coprime pairs, f = reduced vector of
  {c in Z^(d+1) : sum c_i b0^i b1^(d-i) = 0 mod N}  (det N)  -> report |f|, |g|, resultant/N, E-like score (alpha included).
"""
import sys, math, random
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C2')
import numpy as np
import pairs as P
from pairs import pari, score, fmt


def lattice_f(N, d, b0, b1):
    v = [pow(b0, i, N) * pow(b1, d - i, N) % N for i in range(d + 1)]
    vd_inv = int(pari.lift(pari.Mod(v[d], N) ** -1))
    # columns: basis vectors (rows e_i - k_i e_d for i<d, N e_d)
    rows = []
    for i in range(d):
        r = [0] * (d + 1)
        r[i] = 1
        r[d] = (-v[i] * vd_inv) % N
        rows.append(r)
    r = [0] * (d + 1)
    r[d] = N
    rows.append(r)
    M = pari.matrix(d + 1, d + 1, [rows[i][j] for j in range(d + 1) for i in range(d + 1)])  # columns = rows above
    R = M * pari.qflll(M)
    # shortest column (Euclid norm)
    best = None
    for j in range(d + 1):
        c = [int(R[i, j]) for i in range(d + 1)]
        if sum(c[i] * b0 ** i * b1 ** (d - i) for i in range(d + 1)) == 0:
            continue          # f(b0/b1)=0 exactly: f is a multiple of g (reducible), not allowed (Res must be a nonzero multiple of N)
        nrm = sum(x * x for x in c)
        if best is None or nrm < best[0]:
            best = (nrm, c)
    return best[1] if best else [0] * (d + 1)


def main():
    random.seed(7)
    bits = 100
    p = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    q = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    N = p * q          # same N as pairs.py (same seed, same draws)
    d = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    S = float(sys.argv[2]) if len(sys.argv) > 2 else 63000.0
    B = float(sys.argv[3]) if len(sys.argv) > 3 else 1e6
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    lnN = math.log(N)
    print("N=%d (%d digits) d=%d S=%g B=%g M=%d ;  N^(1/(d+1)) = %.3e" % (N, len(str(N)), d, S, B, M, N ** (1.0 / (d + 1))))
    rng = random.Random(3)
    for k in (0, 6, 11, 11.5, 12, 12.25, 12.5, 12.75, 13, 13.5, 14, 15, 16):
        sizes = []
        best = (0, None)
        for _ in range(M):
            b1 = rng.randrange(int(10 ** k), 2 * int(10 ** k) + 1) if k > 0 else 1
            b0 = rng.randrange(int(10 ** k), 2 * int(10 ** k) + 1) if k > 0 else rng.randrange(10 ** 11, 10 ** 12)
            if k > 0 and math.gcd(b0, b1) != 1:
                continue
            if math.gcd(b1, N) != 1 or math.gcd(b0, N) != 1:
                continue
            f = lattice_f(N, d, b0, b1)
            if f[d] == 0:
                continue
            g = [-b0, b1]
            sizes.append(max(abs(x) for x in f))
            (val, s, ln), af, ag = score(f, g, lnN, S, B, skews=(1, 4, 16, 64, 256, 1024), nsamp=120)
            if val > best[0]:
                best = (val, (f, g, s, af, ag))
        sizes.sort()
        if best[1] is None:
            continue
        f, g, s, af, ag = best[1]
        print("k=%2d  |g|~1e%d : median |f|=%.2e  min |f|=%.2e  | best E-like=%.3e (skew %s, alpha_f=%.2f)  |f|=%.2e |g|=%.2e  Res/N check=%s" % (
            k, k, sizes[len(sizes) // 2], sizes[0], best[0], s, af, max(abs(x) for x in f), max(abs(x) for x in g),
            "ok" if sum(f[i] * g[0] ** i * g[1] ** (d - i) if False else 0 for i in range(d + 1)) == 0 else ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
