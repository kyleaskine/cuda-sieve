#!/usr/bin/env python3
"""Monte-Carlo check of the E-like ranking: for the best-scoring pair of each family, sample (a,b) in its best-skew region,
test EXACT B-smoothness of F and G (pari factor with limit), report the joint smooth fraction (pure B-smooth, no large primes)."""
import sys, math, random
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C2')
import numpy as np
import pairs as P
from pairs import pari, score, iroot, base_m, montgomery_22


def smooth(n, B):
    n = abs(int(n))
    if n == 0:
        return False
    fac = pari.factor(n, int(B))
    pr = fac[0]
    return all(int(pr[i]) <= int(B) for i in range(len(pr)))


def evalF(c, a, b):
    d = len(c) - 1
    return sum(c[i] * a ** i * b ** (d - i) for i in range(d + 1))


def main():
    bits, S, B = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    ns = int(sys.argv[4])
    random.seed(7)
    p = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    q = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    N = p * q
    lnN = math.log(N)
    print("N = %d (%d digits)  S=%g B=%g samples=%d" % (N, len(str(N)), S, B, ns))
    cands = {}
    for d in (3, 4, 5):
        m0 = iroot(N, d + 1)
        bv = (0, None)
        for dm in range(400):
            m = m0 + dm
            f = base_m(N, d, m)
            g = [-m, 1]
            (val, s, ln), af, ag = score(f, g, lnN, S, B)
            if val > bv[0]:
                bv = (val, (f, g, s))
        cands["(%d,1) base-m" % d] = bv
    bv = (0, None)
    for (v0, v1) in montgomery_22(N):
        for x in range(-3, 4):
            f = v0
            g = [v1[i] + x * v0[i] for i in range(3)]
            if f[2] == 0 or g[2] == 0:
                continue
            (val, s, ln), af, ag = score(f, g, lnN, S, B, skews=(1, 2, 4, 16), nsamp=150)
            if val > bv[0]:
                bv = (val, (f, g, s))
    cands["(2,2) Montgomery"] = bv
    rng = random.Random(11)
    for name, (val, (f, g, s)) in cands.items():
        A = S * math.sqrt(s)
        Bb = S / math.sqrt(s)
        cnt = both = sf = sg = 0
        while cnt < ns:
            a = rng.randint(-int(A), int(A))
            b = rng.randint(1, max(2, int(Bb)))
            if math.gcd(a, b) != 1:
                continue
            cnt += 1
            okf = smooth(evalF(f, a, b), B)
            okg = smooth(evalF(g, a, b), B)
            sf += okf
            sg += okg
            both += okf and okg
        # area-normalised yield: both/cnt (region area equal for all families by construction: 2*S*S)
        print("%-18s skew %-3s E-like=%.3e  measured: P(F smooth)=%.4f P(G smooth)=%.4f  P(both)=%.3e (%d hits)" % (name, s, val, sf / cnt, sg / cnt, both / cnt, both))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
