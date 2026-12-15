"""Control + no-common-root + root-mod-divisor-only variants with a rational side (g = x - m').
usage: run_rat.py seed variant   variant in {std, shift, other, modp}
"""
import sys, random
from math import isqrt, gcd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from toynfs import *

seed = int(sys.argv[1]); variant = sys.argv[2]
rng = random.Random(seed)
p = rand_prime(40000, 120000, rng)
q = rand_prime(40000, 120000, rng)
while q == p:
    q = rand_prime(40000, 120000, rng)
N = p * q
m = isqrt(N)
c0 = N - m * m
assert (m * m + c0) % N == 0
B = 400
A = int(sys.argv[3]) if len(sys.argv) > 3 else 500
if variant == 'std':
    mr = m
elif variant == 'shift':      # m' = m + 7 with rational pair (a,b) reparametrised (a + 7 b, b): same integer values
    mr = m
elif variant == 'other':      # m' = m + 7 used with the SAME (a,b) on both sides (no common root)
    mr = m + 7
elif variant == 'modp':       # m' = m + p: g(m') = 0 mod p only (root modulo a divisor of N)
    mr = m + p
else:
    raise SystemExit('variant')
s0 = Side('quad', B, (0, c0), 24, rng)
s1 = Side('rat', B, mr, 0, rng)
print(f'N={N} p={p} q={q} m={m} c0={c0} m_rat={mr} variant={variant} cols={s0.ncols}+{s1.ncols}')
cands = std_candidates([s0, s1], A, A)
if variant == 'shift':
    # same integer on the rational side: a'-b'(m+7)... take pair (a+7b,b) for g = x-(m+7): a' - b'(m+7) = a - b m
    cands = [((a, b), (a + 7 * b, b)) for (a, b), _ in cands]
    s1 = Side('rat', B, m + 7, 0, rng)
    # recheck smoothness consistency
rels = []
for p1, p2 in cands:
    v1 = s0.vector(*p1); v2 = s1.vector(*p2)
    if v1 is None or v2 is None:
        continue
    rels.append((p1, p2, v1 | (v2 << s0.ncols)))
ncols = s0.ncols + s1.ncols
print('relations', len(rels), 'columns', ncols)
fac, st = find_factor(N, [s0, s1], rels, 'rat', rng, maxdeps=80, ctx={'m': m})
print('stats', st)
print('factors found', sorted(fac), 'true', sorted([p, q]))
