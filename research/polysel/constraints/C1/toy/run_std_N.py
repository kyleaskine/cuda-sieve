"""Standard (k=1) chain for a given N = p*q for yield comparison with run_k2.py. usage: run_std_N.py p q A bmax B"""
import sys, random
from math import isqrt
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from toynfs import *
p, q, A, bmax, B = map(int, sys.argv[1:6])
rng = random.Random(5)
N = p * q
m = isqrt(N); c0 = N - m * m
s0 = Side('quad', B, (0, c0), 20, rng)
s1 = Side('rat', B, m, 0, rng)
cands = std_candidates([s0, s1], A, bmax)
rels = []
for p1, p2 in cands:
    v1 = s0.vector(*p1); v2 = s1.vector(*p2)
    if v1 is None or v2 is None:
        continue
    rels.append((p1, p2, v1 | (v2 << s0.ncols)))
print(f'N={N} m={m} c0={c0} searched={(2*A+1)*bmax} relations={len(rels)} columns={s0.ncols+s1.ncols}')
fac, st = find_factor(N, [s0, s1], rels, 'rat', rng, maxdeps=80, ctx={'m': m})
print(st, sorted(fac))
