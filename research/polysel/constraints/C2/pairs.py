#!/usr/bin/env python3
"""Explicit polynomial pairs at about 60 digits and their norms / E-like scores (own random composite).

families
  base-m (d,1)      : f = balanced base-m expansion of N, g = x - m  (m scanned over a window; best by score)
  Kleinjung-type (d,1) : g = p x - m non-monic, f = sum a_i x^i with sum a_i m^i p^(d-i) = N, a_d small (my own implementation
                      of the Kleinjung/Montgomery-Murphy non-monic idea; coefficients a_i taken as small residues mod p)
  Montgomery (2,2)  : w with w1^2 - w0 w2 = N, f,g = reduced basis of w^perp
score  E-like:  mean over the region of rho(uF) rho(uG), u = (ln|H| + alpha_H)/ln B, region |a|<=S*sqrt(s), 1<=b<=S/sqrt(s),
skew s optimised on a grid.  alpha(H) = sum_{p<=2000} (1/(p-1) - q_p p/(p^2-1)) ln p  with q_p = number of roots of the binary
form on P^1(F_p).
"""
import sys, math, random
import numpy as np
import cypari2
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C2')
import model

pari = cypari2.Pari()
pari.allocatemem(10**9)
PR = [int(t) for t in pari.primes([1, 2000])]


def alpha(c):
    """c = [c0..cd] coefficients of the binary form sum c_i a^i b^(d-i)"""
    d = len(c) - 1
    poly = pari("+".join("(%d)*x^%d" % (ci, i) for i, ci in enumerate(c)))
    tot = 0.0
    for p in PR:
        if c[d] % p == 0 and all(ci % p == 0 for ci in c):
            return None
        q = len(pari.polrootsmod(poly, p)) if d >= 1 else 0
        if c[d] % p == 0:
            q += 1  # root at infinity (b = 0 direction)
        tot += (1.0 / (p - 1) - q * p / (p * p - 1.0)) * math.log(p)
    return tot


def score(f, g, lnN, S, B, skews=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536), alpha_on=True, nsamp=300, seed=1):
    """returns (best score, best skew, details).  f,g coefficient lists low->high."""
    rng = np.random.RandomState(seed)
    af = alpha(f) if alpha_on else 0.0
    ag = alpha(g) if alpha_on else 0.0
    lnB = math.log(B)
    best = (0.0, None, None)
    for s in skews:
        A = S * math.sqrt(s)
        Bb = S / math.sqrt(s)
        a = rng.uniform(-A, A, nsamp)
        b = rng.uniform(0, Bb, nsamp)
        ok = b > 1
        a, b = a[ok], b[ok]

        def lnH(c):
            d = len(c) - 1
            v = np.zeros_like(a)
            for i, ci in enumerate(c):
                v = v + float(ci) * a ** i * b ** (d - i)
            return np.log(np.maximum(np.abs(v), 1.0))
        uF = np.maximum((lnH(f) + af) / lnB, 0)
        uG = np.maximum((lnH(g) + ag) / lnB, 0)
        val = float(np.mean(np.exp(model.lrho(uF) + model.lrho(uG))))
        if val > best[0]:
            best = (val, s, (float(np.mean(lnH(f))) / math.log(10), float(np.mean(lnH(g))) / math.log(10)))
    return best, af, ag


# ---------- constructions
def iroot(n, k):
    return int(pari.sqrtnint(n, k))


def base_m(N, d, m):
    """balanced base-m expansion  N = sum a_i m^i, |a_i| <= m/2 (f = sum a_i x^i)"""
    a = []
    n = N
    for i in range(d):
        r = n % m
        if r > m // 2:
            r -= m
        a.append(r)
        n = (n - r) // m
    a.append(n)
    return a


def kleinjung_type(N, d, ad, p, m_target=None):
    """g = p x - m (m = root of ad x^d = N mod p, closest to (N/ad)^(1/d)); f from N = sum a_i m^i p^(d-i)"""
    # root of ad x^d - N mod p
    poly = pari("%d*x^%d-%d" % (ad, d, N))
    roots = pari.polrootsmod(poly, p)
    best = None
    mt = iroot(N // ad, d)
    for r in roots:
        r = int(pari.lift(r))
        k = (mt - r) // p
        for kk in (k - 1, k, k + 1, k + 2):
            m = r + kk * p
            if m <= 0:
                continue
            T = N - ad * m ** d
            if T % p:
                continue
            coef = [None] * (d + 1)
            coef[d] = ad
            T //= p
            for i in range(d - 1, 0, -1):
                # a_i m^i = T mod p, take small residue
                ai = (T * pow(m ** i, -1, p)) % p if math.gcd(m, p) == 1 else None
                if ai is None:
                    break
                if ai > p // 2:
                    ai -= p
                coef[i] = ai
                T = (T - ai * m ** i)
                assert T % p == 0
                T //= p
            else:
                coef[0] = T
                # check
                assert sum(coef[i] * m ** i * p ** (d - i) for i in range(d + 1)) == N
                size = max(abs(c) for c in coef)
                if best is None or size < best[0]:
                    best = (size, coef, [-m, p], m)
    return best


def montgomery_22(N, tries=300, seed=0):
    rng = random.Random(seed)
    r = math.isqrt(N)
    out = []
    P = int(r * 0.7)
    for _ in range(tries):
        P = int(pari.nextprime(P + 1 + rng.randrange(1, max(2, 2 * r // tries))))
        if int(pari.kronecker(N, P)) != 1:
            continue
        w1 = int(pari.lift(pari.sqrt(pari.Mod(N % P, P))))
        if w1 > P // 2:
            w1 -= P
        w2 = (w1 * w1 - N) // P
        K = pari.matkerint(pari.matrix(1, 3, [P, w1, w2]))
        R = K * pari.qflll(K)
        v = [[int(R[i, j]) for i in range(3)] for j in range(2)]
        # try small unimodular combinations as second poly
        out.append((v[0], v[1]))
    return out


def fmt(c):
    return "[" + ",".join(str(x) for x in c) + "]"


def main():
    random.seed(7)
    bits = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    p = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    q = int(pari.nextprime(random.getrandbits(bits) | (1 << (bits - 1))))
    N = p * q
    lnN = math.log(N)
    S = float(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 4.8
    B = float(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6.0
    print("N = %d (%d digits) = %d * %d ;  S = %.3g  B = %.3g  (own random composite)" % (N, len(str(N)), p, q, S, B))
    results = []

    def report(name, f, g, extra=""):
        (val, s, ln), af, ag = score(f, g, lnN, S, B)
        mx = lambda c: max(abs(x) for x in c)
        results.append((val, name))
        print("%-34s |f|=%.2e |g|=%.2e  alpha(f)=%.2f alpha(g)=%.2f  best skew %s  mean log10|F|=%.1f |G|=%.1f  E-like=%.3e  %s" % (
            name, mx(f), mx(g), af, ag, s, ln[0], ln[1], val, extra))
        return val

    # base-m families
    for d in (3, 4, 5):
        m0 = iroot(N, d + 1)
        bestv = (0, None)
        for dm in range(0, 400):
            m = m0 + dm * max(1, m0 // 10 ** 6) * 0 + dm
            f = base_m(N, d, m)
            g = [-m, 1]
            (val, s, ln), af, ag = score(f, g, lnN, S, B, alpha_on=True)
            if val > bestv[0]:
                bestv = (val, (f, g, m))
        f, g, m = bestv[1]
        report("base-m (%d,1), best of 400 m" % d, f, g, "f=" + fmt(f))
    # Kleinjung-type
    for d in (3, 4, 5):
        bestv = (0, None)
        cnt = 0
        rng = random.Random(d)
        for trial in range(300):
            ad = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 36, 40, 48, 60, 72, 90, 120, 180, 240, 360, 720, 1260, 2520, 5040])
            lo = 10 ** rng.uniform(0.5 * math.log10(N) / (d + 1), 1.15 * math.log10(N) / (d + 1))
            pp = int(pari.nextprime(int(lo)))
            r = kleinjung_type(N, d, ad, pp)
            if r is None:
                continue
            cnt += 1
            size, f, g, m = r
            (val, s, ln), af, ag = score(f, g, lnN, S, B)
            if val > bestv[0]:
                bestv = (val, (f, g, ad, pp))
        if bestv[1]:
            f, g, ad, pp = bestv[1]
            report("Kleinjung-type (%d,1) best of %d" % (d, cnt), f, g, "ad=%d p=%d f=%s g=%s" % (ad, pp, fmt(f), fmt(g)))
    # Montgomery (2,2)
    bestv = (0, None)
    for (v0, v1) in montgomery_22(N):
        for x in range(-3, 4):
            for y in range(-3, 4):
                if (x, y) == (0, 0) or math.gcd(x, y) != 1:
                    continue
                f = v0
                g = [v1[i] + x * v0[i] for i in range(3)] if y == 1 else None
                if g is None:
                    continue
                if f[2] == 0 or g[2] == 0:
                    continue
                (val, s, ln), af, ag = score(f, g, lnN, S, B, skews=(1, 2, 4, 16), nsamp=150)
                if val > bestv[0]:
                    bestv = (val, (f, g))
    f, g = bestv[1]
    report("Montgomery two-quadratics (2,2)", f, g, "f=%s g=%s" % (fmt(f), fmt(g)))
    results.sort(reverse=True)
    print("ranking by E-like (higher is better):")
    for v, n in results:
        print("   %.3e  %s   (ratio to best %.2f)" % (v, n, results[0][0] / v))


if __name__ == "__main__":
    main()
