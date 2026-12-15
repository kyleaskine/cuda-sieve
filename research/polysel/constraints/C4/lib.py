"""Core helpers for C4: lattice of admissible f for fixed g, skewed L2 norm, exact SVP via PARI."""
import math, random
from math import comb, gcd
from fractions import Fraction
import cypari2
pari = cypari2.Pari()
pari.allocatemem(2*10**9, silent=True)
pari.set_real_precision_bits(512)

def lcm(a, b): return a // gcd(a, b) * b

# ---------- skewed L2 Gram of a binary form of degree d  F = sum c_i x^i y^(d-i) ----------
# region [-sqrt(s), sqrt(s)] x [-1/sqrt(s), 1/sqrt(s)] normalised to [-1,1]^2:
# M_ij = s^(i+j-d) * 4/((i+j+1)(2d-i-j+1)) for i+j even, else 0.
def gram_float(d, s):
    M = [[0.0]*(d+1) for _ in range(d+1)]
    for i in range(d+1):
        for j in range(d+1):
            if (i+j) % 2 == 0:
                M[i][j] = s**(i+j-d) * 4.0/((i+j+1)*(2*d-i-j+1))
    return M

def gram_int(d, P, Q):
    """integer matrix proportional to M for s=P/Q: M'_ij = Lc * 4 * P^(i+j) Q^(2d-i-j)/((i+j+1)(2d-i-j+1)); returns (M', Lc)"""
    Lc = 1
    for i in range(d+1):
        for j in range(d+1):
            if (i+j) % 2 == 0:
                Lc = lcm(Lc, (i+j+1)*(2*d-i-j+1))
    M = [[0]*(d+1) for _ in range(d+1)]
    for i in range(d+1):
        for j in range(d+1):
            if (i+j) % 2 == 0:
                M[i][j] = Lc*4//((i+j+1)*(2*d-i-j+1)) * P**(i+j) * Q**(2*d-i-j)
    return M

def phi(c, M):
    n = len(c)
    return sum(c[i]*M[i][j]*c[j] for i in range(n) for j in range(n))

def lognorm(c, s):
    """ln of sqrt(int F^2) over normalised region with skew s (float); c given as python ints"""
    d = len(c)-1
    M = gram_float(d, s)
    v = [float(x) for x in c]
    val = sum(v[i]*M[i][j]*v[j] for i in range(d+1) for j in range(d+1))
    return 0.5*math.log(max(val, 1e-300))

def best_skew(c, lo=-60.0, hi=60.0):
    """min over s of lognorm; grid in ln s then refine"""
    best = None
    f = lambda u: lognorm(c, math.exp(u))
    grid = [lo + (hi-lo)*k/240 for k in range(241)]
    vals = [f(u) for u in grid]
    k = min(range(len(grid)), key=lambda k: vals[k])
    a = grid[max(k-1, 0)]; b = grid[min(k+1, len(grid)-1)]
    gr = (math.sqrt(5)-1)/2
    x1 = b - gr*(b-a); x2 = a + gr*(b-a)
    f1, f2 = f(x1), f(x2)
    for _ in range(60):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - gr*(b-a); f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + gr*(b-a); f2 = f(x2)
    u = (a+b)/2
    return f(u), math.exp(u)

# ---------- translation / rotation ----------
def translate(c, t):
    d = len(c)-1
    return [sum(c[i]*comb(i, j)*t**(i-j) for i in range(j, d+1)) for j in range(d+1)]

def rotate(f, g, j, delta):
    """f + delta*x^j*g, g=[g0,g1]"""
    f = list(f)
    f[j] += delta*g[0]
    f[j+1] += delta*g[1]
    return f

# ---------- admissible lattice for g = b x - a ----------
def lattice_basis(a, b, N, d):
    """basis (rows) of {c in Z^{d+1}: sum c_i a^i b^(d-i) = 0 mod N}; requires gcd(b,N)=1"""
    w = [pow(a, i, N)*pow(b, d-i, N) % N for i in range(d+1)]
    w0inv = pow(w[0], -1, N)
    rows = [[N]+[0]*d]
    for i in range(1, d+1):
        r = [0]*(d+1); r[i] = 1; r[0] = (-w[i]*w0inv) % N
        rows.append(r)
    return rows

def lll_rows(rows):
    A = pari.matrix(len(rows[0]), len(rows), [rows[i][j] for j in range(len(rows[0])) for i in range(len(rows))])
    T = pari.qflll(A)
    B = A*T
    return [[int(B[j, i]) for j in range(B.ncols() and len(rows[0]))] for i in range(B.ncols())]

def svp_exact(rows, d, P, Q, want=1, mult=1):
    """exact shortest nonzero vectors of lattice (rows) in the skew-(P/Q) L2 norm. Returns list of (phi, vec) sorted."""
    # pre-reduce by LLL in the metric (use float Gram through qflllgram? use integer Gram directly)
    Mi = gram_int(d, P, Q)
    n = len(rows)
    def gram(rs):
        return [[phi_bil(rs[i], rs[j], Mi) for j in range(n)] for i in range(n)]
    G = gram(rows)
    Gm = pari.matrix(n, n, [G[i][j] for i in range(n) for j in range(n)])
    T = pari.qflllgram(Gm)
    # T columns = new basis in terms of old
    newrows = []
    for k in range(n):
        v = [sum(int(T[i, k])*rows[i][c] for i in range(n)) for c in range(len(rows[0]))]
        newrows.append(v)
    G = gram(newrows)
    Gm = pari.matrix(n, n, [G[i][j] for i in range(n) for j in range(n)])
    bound = min(G[i][i] for i in range(n))*mult
    cands = fincke_pohst(G, bound)
    out = []
    for co in cands:
        v = [sum(co[i]*newrows[i][c] for i in range(n)) for c in range(len(rows[0]))]
        out.append((phi(v, Mi), v))
    out.sort(key=lambda z: z[0])
    return out, Mi

def phi_bil(u, v, M):
    n = len(u)
    return sum(u[i]*M[i][j]*v[j] for i in range(n) for j in range(n))

def genN(bits_each, seed):
    import sympy
    rng = random.Random(seed)
    def rp():
        while True:
            x = rng.getrandbits(bits_each) | (1 << (bits_each-1)) | 1
            if sympy.isprime(x): return x
    p = rp(); q = rp()
    while q == p: q = rp()
    return p*q, p, q

def iroot(n, k):
    lo, hi = 0, 1 << (n.bit_length()//k + 2)
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid**k <= n: lo = mid
        else: hi = mid-1
    return lo


import mpmath
mpmath.mp.dps = 400
def fincke_pohst(G, bound):
    """all nonzero x (up to sign, first nonzero coord > 0) with x^T G x <= bound (integers, G positive definite)."""
    n = len(G)
    mp = mpmath.mp
    # Cholesky-like: q_ii, q_ij such that x^T G x = sum_i q_ii (x_i + sum_{j>i} q_ij x_j)^2
    q = [[mp.mpf(G[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            q[j][i] = q[i][j]
            q[i][j] = q[i][j]/q[i][i]
        for k in range(i+1, n):
            for l in range(k, n):
                q[k][l] -= q[k][i]*q[i][l]
    B = mp.mpf(bound)*(1+mp.mpf(10)**-40)
    res = []
    x = [0]*n
    def rec(i, rem):
        if i < 0:
            if any(x): res.append(list(x))
            if len(res) > 300000: raise RuntimeError('too many')
            return
        c = sum(q[i][j]*x[j] for j in range(i+1, n))
        r = mpmath.sqrt(rem/q[i][i]) if rem > 0 else mp.mpf(0)
        lo = int(mpmath.ceil(-c - r)); hi = int(mpmath.floor(-c + r))
        for xi in range(lo, hi+1):
            x[i] = xi
            t = q[i][i]*(xi + c)**2
            if t <= rem:
                rec(i-1, rem - t)
        x[i] = 0
    rec(n-1, B)
    # keep one of +-v
    out = []
    for v in res:
        first = next(a for a in v if a != 0)
        if first > 0: out.append(v)
    return out


# ---------- exact optimum over irreducible-compatible f (f(a,b) = c*N, c != 0) via CVP in the rank-d lattice g*Z[x]_{<d} ----------
def egcd_list(ws):
    """returns coefficients x_i with sum x_i ws_i = gcd"""
    g = ws[0]; xs = [1] + [0]*(len(ws)-1)
    for i in range(1, len(ws)):
        # g' = gcd(g, ws[i]) = u*g + v*ws[i]
        a0, b0 = g, ws[i]
        x0, x1, y0, y1 = 1, 0, 0, 1
        while b0:
            qq = a0 // b0
            a0, b0 = b0, a0 - qq*b0
            x0, x1 = x1, x0 - qq*x1
            y0, y1 = y1, y0 - qq*y1
        g = a0
        xs = [x*x0 for x in xs]; xs[i] = y0
    if g < 0:
        g = -g; xs = [-x for x in xs]
    return g, xs

def cvp_min(G, y, accept):
    """branch-and-bound CVP with Schnorr-Euchner ordering and shrinking radius; accept(x)->bool filters leaves.
    returns (x, value_mp). Radius starts infinite (first leaf found by Babai-like descent)."""
    n = len(G); mp = mpmath.mp
    q = [[mp.mpf(G[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            q[j][i] = q[i][j]; q[i][j] = q[i][j]/q[i][i]
        for k in range(i+1, n):
            for l in range(k, n):
                q[k][l] -= q[k][i]*q[i][l]
    best = [None, None]
    x = [0]*n
    def rec(i, cost):
        if i < 0:
            if accept(x):
                if best[1] is None or cost < best[1]:
                    best[0] = list(x); best[1] = cost
            return
        cen = y[i] - sum(q[i][j]*(x[j]-y[j]) for j in range(i+1, n))
        c0 = int(mpmath.nint(cen))
        k = 0
        while True:
            xs_ = (c0,) if k == 0 else (c0 + k, c0 - k)
            ts = [cost + q[i][i]*(xi - cen)**2 for xi in xs_]
            if best[1] is not None and min(ts) >= best[1]:
                break
            for xi, t in zip(xs_, ts):
                if best[1] is not None and t >= best[1]: continue
                x[i] = xi
                rec(i-1, t)
            x[i] = 0
            k += 1
            if k > 10**8: break
    rec(n-1, mp.mpf(0))
    return best

def best_f(a, b, N, d, P, Q, cmax=4, want_deg=True, cmin=1):
    """exact minimiser of skew-(P/Q) L2 norm of F over f in Z[x]_{<=d} with f(a/b)b^d = c*N, 1<=|c|<=cmax (c>0 by sign symmetry),
    f_d != 0. Returns (phi_true_scaled, f, c)."""
    Mi = gram_int(d, P, Q)
    Lc = Mi[0][0]*(1*(2*d+1))//4
    ws = [a**i * b**(d-i) for i in range(d+1)]
    g1, xs = egcd_list(ws)
    assert g1 == 1
    f0 = [N*x for x in xs]                       # f0(a,b) = N
    # lattice basis g x^i  (g = b x - a): coefficient vectors
    Lam = []
    for i in range(d):
        v = [0]*(d+1); v[i] += -a; v[i+1] += b
        Lam.append(v)
    n = d
    G = [[phi_bil(Lam[i], Lam[j], Mi) for j in range(n)] for i in range(n)]
    Gm = pari.matrix(n, n, [G[i][j] for i in range(n) for j in range(n)])
    T = pari.qflllgram(Gm)
    Lam2 = [[sum(int(T[i, k])*Lam[i][c] for i in range(n)) for c in range(d+1)] for k in range(n)]
    G = [[phi_bil(Lam2[i], Lam2[j], Mi) for j in range(n)] for i in range(n)]
    best = None
    mp = mpmath.mp
    Gmp = mpmath.matrix(G)
    for c in range(cmin, cmax+1):
        tgt = [c*x for x in f0]
        bvec = mpmath.matrix([phi_bil(Lam2[i], tgt, Mi) for i in range(n)])
        # y solves G y = bvec  (projection of target onto lattice span): f = tgt - sum y_i Lam2_i
        y = mpmath.lu_solve(Gmp, bvec)
        # Babai
        xb = [int(mpmath.nint(v)) for v in y]
        f = [tgt[k] - sum(xb[i]*Lam2[i][k] for i in range(n)) for k in range(d+1)]
        ph = phi(f, Mi)
        def accept(x, tgt=tgt):
            fd = tgt[d] - sum(x[i]*Lam2[i][d] for i in range(n))
            return (fd != 0) or (not want_deg)
        xb2, val = cvp_min(G, list(y), accept)
        f = [tgt[k] - sum(xb2[i]*Lam2[i][k] for i in range(n)) for k in range(d+1)]
        cand = (phi(f, Mi), f)
        if cand and (best is None or cand[0] < best[0]): best = (cand[0], cand[1], c)
    if best is None: return None
    return float(mpmath.mpf(best[0])/(Lc*mpmath.mpf(P)**d/mpmath.mpf(Q)**d)), best[1], best[2]

def check_phi(f, d, P, Q):
    """float cross-check of skewed norm: returns phi_true via gram_float"""
    M = gram_float(d, P/Q)
    return sum(f[i]*M[i][j]*f[j] for i in range(d+1) for j in range(d+1))
