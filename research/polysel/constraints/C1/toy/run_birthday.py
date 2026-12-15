"""(d) no common root (m' = m+7, same (a,b) on both sides).  kappa(S) = f'(m)^2 prod(a-bm) / prod(a-bm') = (X_S/Y_S)^2 mod N
for each F2-dependency S.  If kappa(S1) = kappa(S2) with S1 != S2 then w = X1*Y2/(X2*Y1) has w^2 = 1 mod N, and w != +-1 with prob 1/2.
Cost: birthday collision among ~sqrt(N/2) random dependencies (random XOR-combinations of the nullspace basis).
usage: run_birthday.py seed A maxsamples
"""
import sys, random, time
from math import isqrt, gcd
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from toynfs import *
seed = int(sys.argv[1]); A = int(sys.argv[2]); maxs = int(sys.argv[3])
rng = random.Random(seed)
p = rand_prime(30000, 80000, rng); q = rand_prime(30000, 80000, rng)
N = p * q; m = isqrt(N); c0 = N - m * m; mr = m + 7; B = 400
s0 = Side('quad', B, (0, c0), 24, rng); s1 = Side('rat', B, mr, 0, rng)
cands = std_candidates([s0, s1], A, A)
rels = []
for p1, p2 in cands:
    v1 = s0.vector(*p1); v2 = s1.vector(*p2)
    if v1 is None or v2 is None: continue
    rels.append((p1, p2, v1 | (v2 << s0.ncols)))
deps = nullspace([r[2] for r in rels], s0.ncols + s1.ncols)
print('N', N, 'p', p, 'q', q, 'relations', len(rels), 'nullspace dim', len(deps), 'sqrt(N/2)', int((N / 2) ** 0.5))
dmask = [sum(1 << j for j in d) for d in deps]
ratio = [((a - b * m) % N) * pow((a - b * mr) % N, -1, N) % N for (a, b), _, _ in rels]
fp2 = (2 * m) ** 2 % N
seen = {}
t0 = time.time()
def sqrts(S):
    idx = [j for j in range(len(rels)) if (S >> j) & 1]
    P = (1, 0); V = 1
    for j in idx:
        a, b = rels[j][0]; P = qmul(P, (a, -b), 0, c0); V *= (a - b * mr)
    fp = (0, 2); Q = qmul(qmul(fp, fp, 0, c0), P, 0, c0)
    r0 = qsqrt(Q, 0, c0)
    Y0 = isqrt(abs(V))
    if r0 is None or Y0 * Y0 != V: return None
    return (r0[0] + r0[1] * m) % N, Y0 % N
tot = 0; nontriv = 0; found = set()
for it in range(maxs):
    S = 0
    for dm in dmask:
        if rng.getrandbits(1): S ^= dm
    if S == 0: continue
    k = fp2
    j = 0; Sx = S
    while Sx:
        if Sx & 1: k = k * ratio[j] % N
        Sx >>= 1; j += 1
    if k in seen and seen[k] != S:
        S1, S2 = seen[k], S
        r1, r2 = sqrts(S1), sqrts(S2)
        if r1 is None or r2 is None: continue
        w = r1[0] * r2[1] * pow(r2[0] * r1[1], -1, N) % N
        assert w * w % N == 1
        g = gcd(w - 1, N)
        tot += 1
        print(f'collision after {it+1} samples ({time.time()-t0:.1f}s): w^2=1, gcd(w-1,N)={g}', 'NONTRIVIAL' if 1 < g < N else 'trivial')
        if 1 < g < N:
            found.add(g); break
    else:
        seen[k] = S
print('samples', it + 1, 'factor', sorted(found), 'true', sorted([p, q]))
