#!/usr/bin/env python3
"""End-to-end NFS chain with TWO QUADRATIC polynomials (deg f = deg g = 2), no linear polynomial.

Montgomery's two-quadratics construction (derived here, checked numerically):
  pick w = (w0,w1,w2) in Z^3 with w1^2 - w0*w2 = N  (so w1^2 = w0*w2 mod N: a geometric progression
  with ratio m = w1/w0 mod N).  Every integer vector v=(c0,c1,c2) with v.w = 0 gives the polynomial
  c2 x^2 + c1 x + c0 with root m mod N.  The orthogonal lattice has rank 2, det |w| ~ sqrt(N), so a reduced
  basis gives two quadratics with coefficients ~ N^(1/4)  (resultant bound ||f||^2 ||g||^2 >= N is met).
Then: sieve (a,b) with F(a,b)G(a,b) smooth, F2-linear algebra over prime IDEALS of both fields + quadratic
characters on both sides, square roots in both quadratic fields, X^2 = Y^2 mod N, gcd.
Usage: demo_chain.py SEED NDIGITS_HALF S B
"""
import sys, random, math
import cypari2
import numpy as np

pari = cypari2.Pari()
pari.allocatemem(2 * 10**9)
pari.default("parisizemax", 3 * 10**9) if False else None


def gen_N(seed, bits_half):
    random.seed(seed)
    p = int(pari.nextprime(random.getrandbits(bits_half) | (1 << (bits_half - 1))))
    q = int(pari.nextprime(random.getrandbits(bits_half) | (1 << (bits_half - 1))))
    return p, q, p * q


def kernel_basis(w):
    """reduced basis of {v in Z^3 : v.w = 0}"""
    M = pari.matrix(1, 3, list(w))
    K = pari.matkerint(M)          # 3x2
    R = K * pari.qflll(K)
    cols = [[int(R[i, j]) for i in range(3)] for j in range(2)]
    return cols


def build_pair(N, tries=400):
    """search P ~ sqrt(N) with N a QR; return best (f,g,m) as coefficient lists [c0,c1,c2]"""
    r = math.isqrt(N)
    best = None
    P = r // 2
    for _ in range(tries):
        P = int(pari.nextprime(P + 1 + random.randrange(1, 3 * r // tries + 2)))
        if P > 3 * r:
            break
        if int(pari.kronecker(N, P)) != 1:
            continue
        w1 = int(pari.lift(pari.sqrt(pari.Mod(N % P, P))))
        if w1 > P // 2:
            w1 -= P
        w2 = (w1 * w1 - N) // P
        assert w1 * w1 - P * w2 == N
        B = kernel_basis((P, w1, w2))
        sz = max(max(abs(c) for c in v) for v in B)
        if best is None or sz < best[0]:
            best = (sz, P, w1, w2, B)
    sz, P, w1, w2, B = best
    m = int(pari.lift(pari.Mod(w1, N) / pari.Mod(P, N)))
    return B, m, (P, w1, w2)


def disc(c):
    return c[1] ** 2 - 4 * c[2] * c[0]


def pick_negdisc(B, N, m, real=False):
    """combos x*v1+y*v2 with negative disc; choose two small independent ones"""
    cands = []
    for x in range(-6, 7):
        for y in range(-6, 7):
            if (x, y) == (0, 0) or math.gcd(x, y) != 1:
                continue
            c = [x * B[0][i] + y * B[1][i] for i in range(3)]
            if c[2] == 0 or (disc(c) <= 0 if real else disc(c) >= 0) or (real and int(pari.issquare(disc(c)))):
                continue
            if int(pari.issquare(-disc(c))) and False:
                pass
            nrm = max(abs(t) for t in c)
            cands.append((nrm, (x, y), c))
    cands.sort()
    f = cands[0]
    for g in cands[1:]:
        if abs(f[1][0] * g[1][1] - f[1][1] * g[1][0]) == 1:   # keeps resultant-optimal pair (unimodular)
            return f[2], g[2]
    return cands[0][2], cands[1][2]


def evalpoly(c, x, mod=None):
    v = c[0] + c[1] * x + c[2] * x * x
    return v % mod if mod else v


def smooth_prefilter(F, primes, bound):
    v = np.abs(F).astype(np.int64)
    for p in primes:
        while True:
            mk = (v % p == 0)
            if not mk.any():
                break
            v[mk] //= p
    return v == 1


def idealkey(pr):
    return (int(pr[0]), tuple(int(t) for t in pari.Vec(pr[1])))


DEBUG = False


def main():
    seed, bh, S, Bd = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    p, q, N = gen_N(seed, bh)
    print("N =", N, "= %d * %d" % (p, q), "(%d digits)" % len(str(N)))
    random.seed(seed + 1)
    B, m, w = build_pair(N)
    import os
    REAL = os.environ.get('REAL', '0') == '1'
    f, g = pick_negdisc(B, N, m, REAL)
    for name, c in (("f", f), ("g", g)):
        print(name, "coeffs [c0,c1,c2] =", c, " disc =", disc(c), " f(m) mod N =", evalpoly(c, m, N))
        assert evalpoly(c, m, N) == 0
    res = int(pari.polresultant(pari("%d*x^2+%d*x+%d" % (f[2], f[1], f[0])), pari("%d*x^2+%d*x+%d" % (g[2], g[1], g[0]))))
    print("Res(f,g) =", res, " Res/N =", res / N, " max coeff f,g:", max(map(abs, f)), max(map(abs, g)), " N^(1/4) =", N ** 0.25)
    fp = pari("%d*x^2+%d*x+%d" % (f[2], f[1], f[0]))
    gp_ = pari("%d*y^2+%d*y+%d" % (g[2], g[1], g[0]))
    gpol0 = pari("%d*x^2+%d*x+%d" % (g[2], g[1], g[0]))
    # omega = c2*alpha is integral: x^2 + c1 x + c0*c2.  a - b*alpha = (c2*a - b*omega)/c2 .
    mon = lambda c: pari("x^2+%d*x+%d" % (c[1], c[0] * c[2]))
    nff = pari.nfinit(mon(f))
    nfg = pari.nfinit(mon(g))
    # sieve region
    primes = [int(t) for t in pari.primes([1, Bd])]
    A = np.arange(-S, S + 1, dtype=np.int64)
    pairs = []
    for b in range(1, S + 1):
        a = A[np.gcd(A, b) == 1]
        Fv = f[2] * a * a + f[1] * a * b + f[0] * b * b
        Gv = g[2] * a * a + g[1] * a * b + g[0] * b * b
        ok = smooth_prefilter(Fv, primes, Bd) & smooth_prefilter(Gv, primes, Bd)
        for aa in a[ok]:
            pairs.append((int(aa), b))
    print("region |a|<=%d, 1<=b<=%d, B=%d : %d (a,b) with F and G both %d-smooth (full smooth only, no large primes)" % (S, S, Bd, len(pairs), Bd))

    # characters: primes q > Bd with a root of f (resp g) mod q
    def char_roots(c, count):
        out = []
        qq = Bd + 1
        while len(out) < count:
            qq = int(pari.nextprime(qq + 1))
            if c[2] % qq == 0:
                continue
            for s in range(qq):
                if evalpoly(c, s, qq) == 0:
                    out.append((qq, s))
                    break
        return out
    import os
    NCH = int(os.environ.get("NCHAR", "40"))
    chf = char_roots(f, NCH)
    chg = char_roots(g, NCH)

    def leg(x, qq):
        x %= qq
        if x == 0:
            return 0
        return 1 if pow(x, (qq - 1) // 2, qq) == 1 else -1

    # ideal factorisation + rows
    colidx = {}
    rows = []
    kept = []
    for (a, b) in pairs:
        row = {}
        bad = False
        for tag, nf, c in (("f", nff, f), ("g", nfg, g)):
            z = pari.Mod((c[2] * a - b * pari("x")) / c[2], mon(c))
            fac = pari.idealfactor(nf, z)
            for i in range(len(fac[0])):
                e = int(fac[1][i])
                if e % 2:
                    k = (tag,) + idealkey(fac[0][i])
                    row[k] = row.get(k, 0) ^ 1
        if REAL:
            for tag, c in (("f", f), ("g", g)):
                dsc = disc(c)
                for i, sg in enumerate((1, -1)):
                    th = (-c[1] + sg * math.sqrt(dsc)) / (2 * c[2])   # real root of c2 x^2 + c1 x + c0
                    if a - b * th < 0:
                        row[("sgn", tag, i)] = 1
        for tag, ch in (("f", chf), ("g", chg)):
            for j, (qq, s) in enumerate(ch):
                v = leg(a - b * s, qq)
                if v == 0:
                    bad = True
                    break
                if v == -1:
                    row[("chi", tag, j)] = 1
            if bad:
                break
        if bad:
            continue
        kept.append((a, b))
        rows.append(row)
    cols = {}
    for r in rows:
        for k, v in r.items():
            if v and k not in cols:
                cols[k] = len(cols)
    print("relations kept:", len(rows), " columns (ideals+characters):", len(cols))
    nvec = []
    for r in rows:
        x = 0
        for k, v in r.items():
            if v:
                x |= 1 << cols[k]
        nvec.append(x)
    # F2 left kernel
    piv = {}
    kernel = []
    for i, x in enumerate(nvec):
        comb = 1 << i
        while x:
            h = x.bit_length() - 1
            if h in piv:
                x ^= piv[h][0]
                comb ^= piv[h][1]
            else:
                piv[h] = (x, comb)
                break
        if x == 0:
            kernel.append(comb)
    print("kernel vectors:", len(kernel))

    fprime = lambda c, t: c[1] + 2 * c[2] * t
    found = False
    stats = {"notsq_f": 0, "notsq_g": 0, "trivial": 0, "ok": 0}
    for kv in kernel:
        idx = [i for i in range(len(rows)) if (kv >> i) & 1]
        zf = pari("Mod(1,%s)" % str(fp))
        zg = pari("Mod(1,%s)" % str(pari("%d*x^2+%d*x+%d" % (g[2], g[1], g[0]))))
        zf = pari.Mod(1, fp)
        gpol = pari("%d*x^2+%d*x+%d" % (g[2], g[1], g[0]))
        zg = pari.Mod(1, gpol)
        for i in idx:
            a, b = kept[i]
            zf *= pari.Mod(a - b * pari("x"), fp)
            zg *= pari.Mod(a - b * pari("x"), gpol)
        roots = []
        okk = True
        if DEBUG:
            for tag2, nf2, zz, c2_ in (("f", nff, zf, f), ("g", nfg, zg, g)):
                zi = pari.Mod(pari.lift(zz) * c2_[2], mon(c2_)) if False else None
            print("dep size", len(idx))
        for tag, z, poly in (("f", zf, fp), ("g", zg, gpol)):
            # sqrt in quadratic field: w = (z + s)/t, s^2 = Norm(z), t^2 = Tr(z) + 2 s
            nz = pari.norm(z)
            if not int(pari.issquare(nz)):
                stats["notsq_" + tag] += 1
                okk = False
                break
            s0 = pari.sqrtint(pari.numerator(nz)) / pari.sqrtint(pari.denominator(nz))
            w = None
            for s in (s0, -s0):
                t2 = pari.trace(z) + 2 * s
                if int(pari.issquare(t2)) and t2 != 0:
                    t = pari.sqrtint(pari.numerator(t2)) / pari.sqrtint(pari.denominator(t2))
                    cand = (z + s) / t
                    if cand * cand == z:
                        w = cand
                        break
            if w is None:
                if stats["notsq_" + tag] < 2:
                    print("DEBUG", tag, "norm square, but z not a square in K; Tr(z)+2s square? s0^2==norm:", s0 * s0 == nz,
                          [bool(int(pari.issquare(pari.trace(z) + 2 * ss))) for ss in (s0, -s0)])
                stats["notsq_" + tag] += 1
                okk = False
                break
            roots.append(w)
        if not okk:
            continue
        # map W = f'(alpha) * w to Z/N via alpha -> m
        vals = []
        for (w, poly, c) in ((roots[0], fp, f), (roots[1], gpol, g)):
            W = w * pari.Mod(c[1] + 2 * c[2] * pari("x"), poly)
            Wp = pari.lift(W)          # u + v*x, rational coefficients
            # evaluate at x=m mod N (denominators are powers of primes dividing c2: invertible mod N)
            val = pari.Mod(Wp.subst("x", m), N)
            vals.append(int(pari.lift(val)))
        X, Y = vals
        # X^2 = f'(m)^2 * prod(a-bm), Y^2 = g'(m)^2 * prod(a-bm)
        prod_am = 1
        for i in idx:
            a, b = kept[i]
            prod_am = prod_am * (a - b * m) % N
        assert X * X % N == (fprime(f, m) ** 2 * prod_am) % N, "f-side identity failed"
        assert Y * Y % N == (fprime(g, m) ** 2 * prod_am) % N, "g-side identity failed"
        lhs = X * fprime(g, m) % N
        rhs = Y * fprime(f, m) % N
        assert lhs * lhs % N == rhs * rhs % N
        d = math.gcd(lhs - rhs, N)
        if 1 < d < N:
            stats["ok"] += 1
            if not found:
                print("dependency with %d relations: gcd(X*g'(m) - Y*f'(m), N) = %d  (true factors %d, %d)" % (len(idx), d, p, q))
                found = True
        else:
            stats["trivial"] += 1
    print("per-dependency outcomes:", stats)
    print("FACTOR FOUND" if found else "no factor")


if __name__ == "__main__":
    main()
