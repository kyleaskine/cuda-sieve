#!/usr/bin/env python3
"""What the 'tiny f' (Joux-Lercier-type) pair would give IF one could find a root of f mod N (here we cheat: we know p,q of our own
random composite).  f of degree d, coefficients in {-2..2}, root m mod N via CRT; g = shortest vector (degree <= d-1) of the rank-d
lattice {c : sum c_i m^i = 0 mod N}.  Compare E-like with the base-m numbers from pairs.py.  This is NOT a usable method for factoring:
the root m is exactly the information that requires the factorisation (Rabin)."""
import sys, math, random, itertools
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C2')
import pairs as P
from pairs import pari, score


def lattice_deg(N, m, dd):
    """short vectors of {c in Z^(dd+1): sum c_i m^i = 0 mod N}"""
    v = [pow(m, i, N) for i in range(dd + 1)]
    inv = int(pari.lift(pari.Mod(v[dd], N) ** -1)) if math.gcd(v[dd], N) == 1 else None
    if inv is None:
        return []
    rows = []
    for i in range(dd):
        r = [0] * (dd + 1)
        r[i] = 1
        r[dd] = (-v[i] * inv) % N
        rows.append(r)
    r = [0] * (dd + 1)
    r[dd] = N
    rows.append(r)
    M = pari.matrix(dd + 1, dd + 1, [rows[i][j] for j in range(dd + 1) for i in range(dd + 1)])
    R = M * pari.qflll(M)
    return [[int(R[i, j]) for i in range(dd + 1)] for j in range(dd + 1)]


def main():
    bits, S, B = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    random.seed(7)
    p = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    q = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    N = p * q
    lnN = math.log(N)
    print("N = %d (%d digits); S=%g B=%g" % (N, len(str(N)), S, B))
    for d in (2, 3, 4, 5):
        best = (0, None)
        n = 0
        for coefs in itertools.product(range(-2, 3), repeat=d):
            f = list(coefs) + [1]
            if f[0] == 0:
                continue
            fp = pari("+".join("(%d)*x^%d" % (c, i) for i, c in enumerate(f)))
            if not int(pari.polisirreducible(fp)):
                continue
            rp = [int(pari.lift(t)) for t in pari.polrootsmod(fp, p)]
            rq = [int(pari.lift(t)) for t in pari.polrootsmod(fp, q)]
            if not rp or not rq:
                continue
            for a in rp[:2]:
                for b in rq[:2]:
                    m = int(pari.lift(pari.chinese(pari.Mod(a, p), pari.Mod(b, q))))
                    assert sum(f[i] * pow(m, i, N) for i in range(d + 1)) % N == 0
                    vecs = lattice_deg(N, m, d - 1)
                    vecs = [v for v in vecs if v[d - 1] != 0]
                    if not vecs:
                        continue
                    g = min(vecs, key=lambda v: max(abs(x) for x in v))
                    n += 1
                    (val, s, ln), af, ag = score(f, g, lnN, S, B, skews=(1, 2, 4, 16), nsamp=150)
                    if val > best[0]:
                        best = (val, (f, g, s, af, ag))
            if n > 400:
                break
        if best[1]:
            f, g, s, af, ag = best[1]
            res = int(pari.polresultant(pari("+".join("(%d)*x^%d" % (c, i) for i, c in enumerate(f))), pari("+".join("(%d)*x^%d" % (c, i) for i, c in enumerate(g)))))
            print("tiny-f (%d,%d): tried %d (f,m); best E-like=%.3e skew %s alpha_f=%.2f alpha_g=%.2f |f|=%d |g|=%.2e Res/N=%.3f  f=%s g=%s" % (
                d, d - 1, n, best[0], s, af, ag, max(abs(x) for x in f), max(abs(x) for x in g), res / N, f, g))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
