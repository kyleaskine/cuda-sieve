"""Toy NFS, degree 2 (f = x^2 - D, D = m^2 - N, g = x - m), N ~ 14-16 digits, own random primes.
Checks the whole chain relations -> F_2 dependency -> squares -> gcd for the C7 relaxations:
  mode 'sym'  : B_F = B_G, both sides fully smooth                    (baseline = C7 as stated)
  mode 'asym' : B_F != B_G, both sides fully smooth                   (different bounds per side)
  mode 'lp'   : B_F != B_G and G may carry ONE large prime in (B_G, B_G^2] (partial relations combined by matching)
usage: toy_nfs.py seed digits A BF BG mode
"""
import sys, math, random
import numpy as np
from sympy import primerange, nextprime, isprime, sqrt_mod, jacobi_symbol

seed, digits, A, BF, BG, mode = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
random.seed(seed)
h = digits // 2
while True:
    p = nextprime(random.randrange(10 ** (h - 1), 10 ** h)); q = nextprime(random.randrange(10 ** (h - 1), 10 ** h))
    if p != q: break
N = p * q
m = math.isqrt(N) + 1
D = m * m - N
assert (m * m - D) % N == 0 and math.isqrt(D) ** 2 != D
print(f"N={N} = {p} * {q} ; m={m} D={D}")

# factor bases
primesG = list(primerange(2, BG + 1))
algF = []  # (p, r) ideals: r^2 = D mod p
for pr in primerange(2, BF + 1):
    if D % pr == 0:
        algF.append((pr, 0))
    elif pr > 2 and pow(D % pr, (pr - 1) // 2, pr) == 1:
        r = sqrt_mod(D % pr, pr); algF.append((pr, r)); algF.append((pr, pr - r))
algidx = {pr_r: i for i, pr_r in enumerate(algF)}
Gidx = {pr: i for i, pr in enumerate(primesG)}
# characters: Legendre symbol of (a - b s) mod q, s a root of f mod q, q > BF
chars = []
qq = BF + 1
while len(chars) < 12:
    qq = nextprime(qq)
    if pow(D % qq, (qq - 1) // 2, qq) == 1 and D % qq: chars.append((qq, sqrt_mod(D % qq, qq)))
ncols_fixed = 2 + 1 + len(primesG) + len(algF) + len(chars)   # sign(a-b sqrtD), sign(a+b sqrtD) , sign G , ...
print("columns (fixed part)", ncols_fixed)

def factor_small(n, primes):
    """exact trial factor over list; returns (dict, cofactor)."""
    e = {}
    for pr in primes:
        if n % pr == 0:
            c = 0
            while n % pr == 0: n //= pr; c += 1
            e[pr] = c
    return e, n

rels = []   # (a,b, vecF_ideal_exps, G_exps(dict), lp)
sqD = math.sqrt(D)
for b in range(1, A + 1):
    a = np.arange(-A, A + 1, dtype=np.int64)
    ok = np.gcd(a, b) == 1
    Fv = a * a - D * b * b            # may be negative
    Gv = a - b * m
    rf = np.abs(Fv).copy(); rg = np.abs(Gv).copy()
    for pr in primesG:
        idx = np.nonzero((Gv % pr) == 0)[0] if pr < 50 else np.nonzero(((a - (m % pr) * b) % pr) == 0)[0]
        for i in idx:
            while rg[i] % pr == 0: rg[i] //= pr
    for (pr, r) in algF[::1]:
        idx = np.nonzero(((a - r * b) % pr) == 0)[0]
        for i in idx:
            while rf[i] % pr == 0: rf[i] //= pr
    # a ramified/duplicate roots r and pr-r both processed; the 2nd pass finds nothing left, fine.
    good = ok & (rf == 1)
    if mode == 'lp':
        good &= (rg == 1) | ((rg > BG) & (rg <= BG * BG))
    else:
        good &= (rg == 1)
    for i in np.nonzero(good)[0]:
        aa = int(a[i]); lp = int(rg[i]) if rg[i] > 1 else 0
        rels.append((aa, b, lp))
print("candidate relations:", len(rels), " full(lp=0):", sum(1 for r in rels if r[2] == 0))

# build vectors
def vec_of(aa, b, lp):
    v = 0
    F = aa * aa - D * b * b; G = aa - b * m
    if aa - b * sqD < 0: v ^= 1 << 0
    if aa + b * sqD < 0: v ^= 1 << 1
    if G < 0: v ^= 1 << 2
    off = 3
    eG, _ = factor_small(abs(G), primesG)
    for pr, e in eG.items():
        if e & 1: v ^= 1 << (off + Gidx[pr])
    off += len(primesG)
    # algebraic ideals: each prime p | F with a = r b mod p
    for (pr, r) in algF:
        if (aa - r * b) % pr == 0:
            e = 0; t = abs(F)
            while t % pr == 0: t //= pr; e += 1
            if D % pr == 0 or True:
                if e & 1: v ^= 1 << (off + algidx[(pr, r)])
    off += len(algF)
    for j, (q_, s) in enumerate(chars):
        if jacobi_symbol((aa - b * s) % q_, q_) == -1: v ^= 1 << (off + j)
    return v, eG

# group by large prime; keep only lp matched >=2 times (singleton removal)
from collections import Counter
cnt = Counter(r[2] for r in rels if r[2])
rels = [r for r in rels if r[2] == 0 or cnt[r[2]] >= 2]
lps = sorted({r[2] for r in rels if r[2]})
lpidx = {l: i for i, l in enumerate(lps)}
base = ncols_fixed
rows = []
for (aa, b, lp) in rels:
    v, eG = vec_of(aa, b, lp)
    if lp: v ^= 1 << (base + lpidx[lp])
    rows.append(v)
print("relations used:", len(rows), " large primes matched:", len(lps), " total columns:", base + len(lps))
if len(rows) <= base + len(lps):
    print("not enough relations (need > columns); increase A"); sys.exit(2)

# dependencies over F_2 (bitset gaussian elimination with history)
hist = [1 << i for i in range(len(rows))]
piv = {}
deps = []
for i, v in enumerate(rows):
    hh = hist[i]
    while v:
        t = v.bit_length() - 1
        if t in piv:
            v ^= piv[t][0]; hh ^= piv[t][1]
        else:
            piv[t] = (v, hh); break
    if v == 0: deps.append(hh)
print("dependencies:", len(deps))

def isqrt_exact(n):
    if n < 0: return None
    r = math.isqrt(n)
    return r if r * r == n else None

found = False
for k, dep in enumerate(deps):
    S = [rels[i] for i in range(len(rels)) if (dep >> i) & 1]
    x, y = 1, 0                  # beta = x + y sqrtD
    Y2 = {}                      # exponents of prod |G|
    for (aa, b, lp) in S:
        # (x + y sD)*(aa - b sD) = x aa - y b D + (y aa - x b) sD
        x, y = x * aa - y * b * D, y * aa - x * b
        G = aa - b * m
        eG, rest = factor_small(abs(G), primesG)
        for pr, e in eG.items(): Y2[pr] = Y2.get(pr, 0) + e
        if rest > 1: Y2[rest] = Y2.get(rest, 0) + 1
    if any(e & 1 for e in Y2.values()): continue     # should not happen
    nb = x * x - D * y * y
    s = isqrt_exact(nb)
    if s is None: continue
    for sg in (s, -s):
        t = x + sg
        if t % 2: continue
        u = isqrt_exact(t // 2)
        if u is None or u == 0: continue
        if (2 * u) and y % (2 * u) == 0:
            v = y // (2 * u)
            if u * u + D * v * v == x:
                X = (u + v * m) % N
                Y = 1
                for pr, e in Y2.items(): Y = Y * pow(pr, e // 2, N) % N
                assert (X * X - Y * Y) % N == 0, "X^2 != Y^2"
                g1 = math.gcd(X - Y, N); g2 = math.gcd(X + Y, N)
                print(f"dependency {k}: |S|={len(S)} X^2=Y^2 mod N holds; gcd(X-Y,N)={g1} gcd(X+Y,N)={g2}")
                if 1 < g1 < N: found = True; print("FACTOR", g1, N // g1, "correct:", {g1, N // g1} == {p, q}); break
    if found: break
print("RESULT", "factored" if found else "no factor from the dependencies tried")
