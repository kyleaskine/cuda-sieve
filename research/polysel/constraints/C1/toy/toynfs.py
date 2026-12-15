"""Toy NFS chain (relations -> F2 dependencies -> algebraic/rational square roots -> gcd) for C1 experiments.

Sides:
  'rat'  : g = x - m, relation value n = a - b*m (integer), sqrt is an integer square root.
  'quad' : monic f = x^2 + c1 x + c0 with negative discriminant (imaginary quadratic), value F = a^2 + c1 a b + c0 b^2,
           sqrt computed exactly in Z[alpha] through a complex embedding (mpmath) and verified exactly.
A relation is (pair1, pair2): pair1=(a,b) used on side 1, pair2=(a',b') on side 2 (equal in the standard scheme).
Only used on our own generated toy composites.
"""
import random
from math import gcd, isqrt
import numpy as np
from mpmath import mp, mpf, mpc, sqrt as mpsqrt, nint


def sieve_primes(n):
    s = bytearray([1]) * (n + 1)
    s[0:2] = b'\x00\x00'
    for i in range(2, isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rand_prime(lo, hi, rng):
    while True:
        p = rng.randrange(lo, hi) | 1
        if is_prime(p):
            return p


def legendre(a, p):
    a %= p
    if a == 0:
        return 0
    return 1 if pow(a, (p - 1) // 2, p) == 1 else -1


class Side:
    def __init__(self, kind, B, params, nchar, rng, charstart=None):
        self.kind = kind
        self.B = B
        self.primes = sieve_primes(B)
        self.ncols = 0
        if kind == 'rat':
            self.m = params
            self.cols = {}
            self.ncols = 1  # col 0 = sign
            for p in self.primes:
                self.cols[p] = self.ncols
                self.ncols += 1
            self.chars = []
        else:
            self.c1, self.c0 = params
            c1, c0 = self.c1, self.c0
            self.disc = c1 * c1 - 4 * c0
            assert self.disc < 0
            self.roots = {}
            self.bad = set()
            self.cols = {}
            for p in self.primes:
                rs = [r for r in range(p) if (r * r + c1 * r + c0) % p == 0]
                if self.disc % p == 0:
                    # ramified or non-maximal: Dedekind check for the double root
                    r = rs[0]
                    if (r * r + c1 * r + c0) % (p * p) == 0:
                        self.bad.add(p)
                        continue
                if not rs:
                    continue
                self.roots[p] = rs
                for r in rs:
                    self.cols[(p, r)] = self.ncols
                    self.ncols += 1
            # quadratic characters
            self.chars = []
            q = B + 1
            while len(self.chars) < nchar:
                q += 1
                if not is_prime(q) or self.disc % q == 0:
                    continue
                rs = [r for r in range(q) if (r * r + c1 * r + c0) % q == 0]
                if not rs:
                    continue
                self.chars.append((q, rs[0]))
            self.char0 = self.ncols
            self.ncols += nchar

    # ----- value of the norm-form at a pair
    def value(self, a, b):
        if self.kind == 'rat':
            return a - b * self.m
        return a * a + self.c1 * a * b + self.c0 * b * b

    def smooth_filter(self, A, Bm):
        """A,Bm int64 arrays; returns boolean mask of entries whose value is B-smooth (w.r.t. usable primes)."""
        if self.kind == 'rat':
            v = np.abs(A - Bm * self.m)
            use = self.primes
        else:
            v = A * A + self.c1 * A * Bm + self.c0 * Bm * Bm
            use = [p for p in self.primes if p not in self.bad]
        v = v.copy()
        v[v == 0] = 1 << 60
        for p in use:
            while True:
                m = (v % p == 0)
                if not m.any():
                    break
                v[m] //= p
        return v == 1

    def vector(self, a, b):
        """F2 column vector (python int bitmask) of a relation on this side, or None if not smooth."""
        vec = 0
        if self.kind == 'rat':
            n = a - b * self.m
            if n == 0:
                return None
            if n < 0:
                vec |= 1
                n = -n
            for p in self.primes:
                if n % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    if e & 1:
                        vec ^= 1 << self.cols[p]
            return vec if n == 1 else None
        n = self.value(a, b)
        for p in self.primes:
            if n % p == 0:
                if p in self.bad or p not in self.roots:
                    return None
                e = 0
                while n % p == 0:
                    n //= p
                    e += 1
                rs = self.roots[p]
                if len(rs) == 1:
                    r = rs[0]
                else:
                    r = rs[0] if (a - b * rs[0]) % p == 0 else rs[1]
                if e & 1:
                    vec ^= 1 << self.cols[(p, r)]
        if n != 1:
            return None
        for i, (q, s) in enumerate(self.chars):
            l = legendre(a - b * s, q)
            if l == 0:
                return None
            if l < 0:
                vec ^= 1 << (self.char0 + i)
        return vec


# ---------------- Z[alpha] arithmetic for monic quadratic
def qmul(x, y, c1, c0):
    u1, v1 = x
    u2, v2 = y
    return (u1 * u2 - c0 * v1 * v2, u1 * v2 + u2 * v1 - c1 * v1 * v2)


def qsqrt(Q, c1, c0):
    """exact square root of Q=(u,v) in Z[alpha], alpha^2 = -c1 alpha - c0, imaginary case; None if not a square."""
    u, v = Q
    digs = max(len(str(abs(u))), len(str(abs(v))), 10) + 60
    mp.dps = digs
    disc = c1 * c1 - 4 * c0
    a1 = mpc(mpf(-c1) / 2, mpsqrt(mpf(-disc)) / 2)
    target = mpsqrt(mpc(u) + mpc(v) * a1)
    y = target.imag / a1.imag
    x = target.real - y * a1.real
    xi, yi = int(nint(x)), int(nint(y))
    if qmul((xi, yi), (xi, yi), c1, c0) != (u, v):
        return None
    return xi, yi


def nullspace(rows, ncols):
    """rows: list of ints (column bitmask). returns list of lists of row indices forming dependencies."""
    n = len(rows)
    piv = {}
    deps = []
    for i, r in enumerate(rows):
        r_aug = r
        tag = 1 << i
        while r_aug:
            lb = r_aug.bit_length() - 1
            if lb in piv:
                pr, pt = piv[lb]
                r_aug ^= pr
                tag ^= pt
            else:
                piv[lb] = (r_aug, tag)
                break
        if r_aug == 0:
            deps.append([j for j in range(n) if (tag >> j) & 1])
    return deps


def collect(sides, pairs_iter, need, verbose=False):
    """pairs_iter yields (pair1, pair2); returns list of (pair1, pair2, vec) with combined vector."""
    rels = []
    seen = set()
    for p1, p2 in pairs_iter:
        key = (p1, p2)
        if key in seen:
            continue
        seen.add(key)
        v1 = sides[0].vector(*p1)
        if v1 is None:
            continue
        v2 = sides[1].vector(*p2)
        if v2 is None:
            continue
        rels.append((p1, p2, v1 | (v2 << sides[0].ncols)))
        if len(rels) >= need:
            break
    return rels


def std_candidates(sides, A, bmax):
    """vectorised search of coprime (a,b) with both sides smooth; yields ((a,b),(a,b))."""
    out = []
    a_ax = np.arange(-A, A + 1, dtype=np.int64)
    for b in range(1, bmax + 1):
        a = a_ax
        bb = np.full_like(a, b)
        m = sides[0].smooth_filter(a, bb) & sides[1].smooth_filter(a, bb)
        for av in a[m]:
            av = int(av)
            if gcd(av, b) == 1:
                out.append(((av, b), (av, b)))
    return out


def find_factor(N, sides, rels, mode, rng, maxdeps=60, ctx=None):
    """mode 'rat': side0 quad, side1 rat; mode 'quad2': side0 quad, side1 quad with phi_g(beta)=phi_f(alpha)=t."""
    ncols = sides[0].ncols + sides[1].ncols
    rows = [r[2] for r in rels]
    deps = nullspace(rows, ncols)
    stats = dict(ndeps=len(deps), tried=0, sqrt_fail=0, nontriv=0, trivial=0)
    factors = set()
    rng.shuffle(deps)
    for dep in deps[:maxdeps]:
        stats['tried'] += 1
        s0, s1 = sides
        # algebraic product on side 0
        P = (1, 0)
        for j in dep:
            a, b = rels[j][0]
            P = qmul(P, (a, -b), s0.c1, s0.c0)
        fp = (s0.c1, 2)
        Q = qmul(qmul(fp, fp, s0.c1, s0.c0), P, s0.c1, s0.c0)
        r0 = qsqrt(Q, s0.c1, s0.c0)
        if r0 is None:
            stats['sqrt_fail'] += 1
            continue
        if mode == 'rat':
            V = 1
            for j in dep:
                a, b = rels[j][1]
                V *= (a - b * s1.m)
            if V < 0:
                stats['sqrt_fail'] += 1
                continue
            Y0 = isqrt(V)
            if Y0 * Y0 != V:
                stats['sqrt_fail'] += 1
                continue
            m = ctx['m']
            X = (r0[0] + r0[1] * m) % N
            fpm = (2 * m + s0.c1) % N
            Z = fpm * Y0 % N
            cands = [gcd((X - Z) % N, N), gcd((X + Z) % N, N), gcd((X * X - Z * Z) % N, N)]
        else:
            P1 = (1, 0)
            for j in dep:
                a, b = rels[j][1]
                P1 = qmul(P1, (a, -b), s1.c1, s1.c0)
            gp = (s1.c1, 2)
            Q1 = qmul(qmul(gp, gp, s1.c1, s1.c0), P1, s1.c1, s1.c0)
            r1 = qsqrt(Q1, s1.c1, s1.c0)
            if r1 is None:
                stats['sqrt_fail'] += 1
                continue
            cands = [gcd(gcd(r0[0] - r1[0], r0[1] - r1[1]), N), gcd(gcd(r0[0] + r1[0], r0[1] + r1[1]), N)]
        hit = [g for g in cands if 1 < g < N]
        if hit:
            stats['nontriv'] += 1
            factors.update(hit)
        else:
            stats['trivial'] += 1
    return factors, stats
