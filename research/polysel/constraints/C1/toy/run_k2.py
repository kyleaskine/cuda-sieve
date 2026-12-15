"""k=2 variant: f = x^2 + c0, g = f + N  (both monic imaginary quadratics, common factor f mod N of degree 2).
Ring R = Z/N[t]/(t^2 + c0); phi_f(alpha)=t, phi_g(beta)=t.  Resultant Res(f,g) = N^2 (checked below).
usage: run_k2.py seed c0 A bmax B
"""
import sys, random
from math import isqrt, gcd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from toynfs import *
from sympy import resultant, symbols, Poly
seed, c0, A, bmax, B = map(int, sys.argv[1:6])
rng = random.Random(seed)
p = rand_prime(900, 2500, rng)
q = rand_prime(900, 2500, rng)
while q == p:
    q = rand_prime(900, 2500, rng)
N = p * q
x = symbols('x')
res = resultant(x**2 + c0, x**2 + c0 + N, x)
print(f'N={N} p={p} q={q} c0={c0} Res(f,g)={res} = N^2? {res == N*N}')
s0 = Side('quad', B, (0, c0), 20, rng)
s1 = Side('quad', B, (0, c0 + N), 20, rng)
print('cols', s0.ncols, s1.ncols, 'bad', sorted(s0.bad), sorted(s1.bad))
cands = std_candidates([s0, s1], A, bmax)
rels = []
for p1, p2 in cands:
    v1 = s0.vector(*p1); v2 = s1.vector(*p2)
    if v1 is None or v2 is None:
        continue
    rels.append((p1, p2, v1 | (v2 << s0.ncols)))
print('candidate pairs searched', (2 * A + 1) * bmax, 'relations', len(rels), 'columns', s0.ncols + s1.ncols)
fac, st = find_factor(N, [s0, s1], rels, 'quad2', rng, maxdeps=80)
print('stats', st)
print('factors found', sorted(fac), 'true', sorted([p, q]))
