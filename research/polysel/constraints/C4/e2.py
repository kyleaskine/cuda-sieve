# Line A: larger coefficient ring Z[i].  Lattice of admissible f in Z[i][x] (degree d), common root m in Z/N.
import sys, random, math
sys.path.insert(0,'.')
from lib import *
import sympy
def gen_p1mod4(bits, rng):
    while True:
        x = rng.getrandbits(bits) | (1<<(bits-1)) | 1
        if x % 4 == 1 and sympy.isprime(x): return x
rng = random.Random(5)
def llL(rows):
    n=len(rows); mdim=len(rows[0])
    A = pari.matrix(mdim, n, [rows[i][j] for j in range(mdim) for i in range(n)])
    T = pari.qflll(A); B = A*T
    return [[int(B[r,c]) for r in range(mdim)] for c in range(n)]
for d in (3,4,5):
  for digits in (60,):
    bits = int(digits*3.3219/2)
    p = gen_p1mod4(bits, rng); q = gen_p1mod4(bits, rng); N = p*q
    # sqrt(-1) mod N by CRT (uses the factors: allowed in the experiment, N special-structure scenario)
    sp = int(sympy.sqrt_mod(-1, p)); sq = int(sympy.sqrt_mod(-1, q))
    s = int(sympy.ntheory.modular.crt([p,q],[sp,sq])[0]); assert (s*s+1) % N == 0
    m = rng.randrange(2, N)
    out = []
    # Z lattice rank d+1, det N
    rowsZ = [[N]+[0]*d] + [[(-pow(m,i,N)) % N if k==0 else (1 if k==i else 0) for k in range(d+1)] for i in range(1,d+1)]
    rowsZ = [[N]+[0]*d] + [[(-pow(m,i,N)) % N]+[1 if k==i else 0 for k in range(1,d+1)] for i in range(1,d+1)]
    BZ = llL(rowsZ)
    for v in BZ:
        assert sum(v[i]*pow(m,i,N) for i in range(d+1)) % N == 0
    inf = lambda v: max(abs(x) for x in v)
    lz = inf(BZ[0])
    # Z[i] with hom i->s : rank 2(d+1), det N.  coords (u_0..u_d, v_0..v_d); congruence sum (u_k + s v_k) m^k = 0 mod N
    w = [pow(m,k,N) for k in range(d+1)]
    W = [w[k] for k in range(d+1)] + [(s*w[k]) % N for k in range(d+1)]   # weights for 2(d+1) coords
    n = 2*(d+1)
    rowsI = [[N]+[0]*(n-1)]
    for i in range(1,n):
        r=[0]*n; r[i]=1; r[0]=(-W[i]*pow(W[0],-1,N))%N; rowsI.append(r)
    BI = llL(rowsI)
    for v in BI: assert sum(v[i]*W[i] for i in range(n)) % N == 0
    li = inf(BI[0])
    # Z[i] without hom (target Z[i]/N): two congruences => det N^2
    # (u + i v) as element of Z[i]; condition f(m) = 0 in Z[i]/N means sum u_k m^k = 0 and sum v_k m^k = 0 (m rational integer)
    rows2=[]
    # lattice = L_Z (x) Z^2 : basis from BZ in u part and v part
    BN = [v+[0]*(d+1) for v in BZ] + [[0]*(d+1)+v for v in BZ]
    BN = llL(BN)
    ln_ = inf(BN[0])
    L10 = lambda x: math.log10(x)
    print(f"d={d} N={len(str(N))}dig: log10 N/(d+1)={math.log10(N)/(d+1):.2f}  log10 N/(2(d+1))={math.log10(N)/(2*(d+1)):.2f}"
          f" | LLL sup-norm of f: Z rank {d+1}: {L10(lz):.2f}; Z[i] with hom (rank {n}, det N): {L10(li):.2f}; Z[i] no hom (det N^2): {L10(ln_):.2f}")
