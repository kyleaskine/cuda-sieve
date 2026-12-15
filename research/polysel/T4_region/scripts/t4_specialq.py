#!/usr/bin/env python3
"""Per-special-q region shapes in (i,j) coordinates, CADO c110 polynomial, row c110 (I=2^13, J=2^12), model M2, alg-side special-q.
(a,b) = s*v1 + t*v2, (v1,v2) Gauss-reduced in the skewed norm a^2/skew + skew b^2. Density D(s,t) = P_F(F/q) P_G(G) on a grid of cells.
Compared at equal number of lattice points N0 = I*J (= FK rectangle): (1) FK rectangle, i=s,j=t and i=t,j=s (best of two shown, both reported);
(2) best rectangle over aspect (centred at i=0, j from 0); (3) best rectangle over aspect with free i-centre; (4) superlevel set of D (top cells).
Usage: python3 -B t4_specialq.py <q_index 0..> [cell=8] [half=16384]; appends to raw/specialq.tsv."""
import math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t4lib import *
from t4lib import _primes
from t4_final import ROW, POLY, RUN, build_models
label = 'c110'
p = parse_poly(RUN + POLY[label]); aF, _ = alpha_poly(p['c'], 2000); aG, _ = alpha_poly([p['Y0'], p['Y1']], 2000)
model = build_models(label, aF, aG)[0]['M2']
skew = p['skew']; c = [float(x) for x in p['c']]; y1, y0 = float(p['Y1']), float(p['Y0'])
I, J = 2 ** 13, 2 ** 12
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'raw', 'specialq.tsv')

def roots_mod_q(q):
    xs = np.arange(q, dtype=np.int64); v = np.zeros(q, dtype=np.int64)
    for ci in reversed(p['c']): v = (v * xs + (ci % q)) % q
    return [int(x) for x in np.nonzero(v == 0)[0]]

def reduce_skewed(q, r):
    # lattice a = r b (mod q): basis (q,0), (r,1). Gauss reduction in norm a^2/skew + skew*b^2
    u, v = (q, 0), (r, 1)
    n = lambda w: w[0] * w[0] / skew + skew * w[1] * w[1]
    if n(u) < n(v): u, v = v, u
    while True:
        # v shorter; reduce u by v
        dot = (u[0] * v[0] / skew + skew * u[1] * v[1]) / n(v)
        k = round(dot)
        u = (u[0] - k * v[0], u[1] - k * v[1])
        if n(u) >= n(v): break
        u, v = v, u
    return u, v

def primes_in(lo, hi, rng, n):
    ps = []
    sieve = _primes(hi)
    sieve = sieve[sieve >= lo]
    # log-uniform pick
    targets = np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    return [int(sieve[np.searchsorted(sieve, t) % len(sieve)]) for t in targets]

def density(q, r, cell, half):
    v1, v2 = reduce_skewed(q, r)
    n = int(2 * half / cell)
    cs = (np.arange(n) + 0.5) * cell - half
    D = np.empty((n, n), dtype=np.float32)
    lnq = math.log(q)
    for k in range(0, n, 256):
        S, T = np.meshgrid(cs[k:k + 256], cs, indexing='ij')
        a = S * v1[0] + T * v2[0]; b = S * v1[1] + T * v2[1]
        F = sum(ci * a ** i * b ** (5 - i) for i, ci in enumerate(c)); G = y1 * a + y0 * b
        lD = model.lnD(np.log(np.abs(F) + 1e-300) - lnq, np.log(np.abs(G) + 1e-300))
        D[k:k + 256] = np.exp(lD)
    return D, v1, v2

def prefix(D):
    P = np.zeros((D.shape[0] + 1, D.shape[1] + 1)); P[1:, 1:] = np.cumsum(np.cumsum(D.astype(np.float64), 0), 1); return P
def rect_sum(P, i0, i1, j0, j1): return P[i1, j1] - P[i0, j1] - P[i1, j0] + P[i0, j0]

def evaluate(D, cell, half, swap):
    """swap False: i=axis0 (s), j=axis1 (t >= 0 half). swap True: i=axis1, j=axis0 (s>=0 half)."""
    n = D.shape[0]; mid = n // 2
    Dm = D.T if swap else D                         # now axis0 = i (symmetric), axis1 = j (use j>=0 -> axis1 index >= mid)
    Dh = Dm[:, mid:]                                # j in [0, half)
    P = prefix(Dh)
    N0 = (I // cell) * (J // cell)
    ci = (I // cell); cj = (J // cell)
    ifk0 = mid - ci // 2
    fk = rect_sum(P, ifk0, ifk0 + ci, 0, cj)
    best_c = (0.0, None); best_f = (0.0, None)
    for W in range(max(8, ci // 16), min(n, ci * 16) + 1, max(1, ci // 32)):
        H = int(round(N0 / W))
        if H < 1 or H > Dh.shape[1]: continue
        i0 = mid - W // 2
        if i0 >= 0 and i0 + W <= n:
            y = rect_sum(P, i0, i0 + W, 0, H)
            if y > best_c[0]: best_c = (y, (W * cell, H * cell))
        s = np.arange(0, n - W + 1)
        y = P[s + W, H] - P[s, H] - P[s + W, 0] + P[s, 0]
        k = int(np.argmax(y))
        if y[k] > best_f[0]: best_f = (float(y[k]), (W * cell, H * cell, (s[k] + W / 2 - mid) * cell))
    # superlevel set: top N0 cells of Dh (j>=0 half plane); note that cells with j<0 are equivalent to the point-reflected ones
    flat = Dh.ravel(); idx = np.argpartition(flat, -N0)[-N0:]
    lev = float(flat[idx].astype(np.float64).sum())
    ii, jj = np.divmod(idx, Dh.shape[1])
    inside_fk = float(np.mean((ii >= ifk0) & (ii < ifk0 + ci) & (jj < cj)))
    border = float(np.mean((ii == 0) | (ii == n - 1) | (jj == Dh.shape[1] - 1)))
    ext = (int((ii.max() - ii.min()) * cell), int(jj.max() * cell))
    pt = cell * cell
    # restricted rectangle family: line width I' in {I/2, I, 2I} (power-of-two logI choice per q), same number of points
    p2 = 0.0
    for fac in (0.5, 1.0, 2.0):
        W = int(ci * fac); H = int(round(N0 / W)); i0 = mid - W // 2
        if H <= Dh.shape[1] and i0 >= 0 and i0 + W <= n: p2 = max(p2, rect_sum(P, i0, i0 + W, 0, H))
    # centred half-ellipse (i symmetric, j >= 0), semi-axes Ri, Rj in cells, area pi Ri Rj / 2 = N0 cells
    ell = 0.0
    ig = (np.arange(n) - mid + 0.5)[:, None]; jg = (np.arange(Dh.shape[1]) + 0.5)[None, :]
    for k in np.linspace(-2.5, 2.5, 21):
        Ri = math.sqrt(2 * N0 / math.pi * math.exp(k)); Rj = 2 * N0 / (math.pi * Ri)
        m = (ig / Ri) ** 2 + (jg / Rj) ** 2 <= 1.0
        ell = max(ell, float(Dh[m].astype(np.float64).sum()))
    return dict(p2=p2 * pt, ell=ell * pt, fk=fk * pt, rect=best_c[0] * pt, rect_wh=best_c[1], rectfree=best_f[0] * pt, rectfree_whc=best_f[1], level=lev * pt, inside_fk=inside_fk, border=border, ext=ext)

if __name__ == '__main__':
    qi = int(sys.argv[1]); cell = int(sys.argv[2]) if len(sys.argv) > 2 else 8; half = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
    rng = np.random.default_rng(seed)
    qs = primes_in(240000, 2000000, rng, 16)
    q = qs[qi]
    for r in roots_mod_q(q):
        D, v1, v2 = density(q, r, cell, half)
        res = [evaluate(D, cell, half, sw) for sw in (False, True)]
        line = f"{qi}\t{q}\t{r}\t{cell}\t{half}\t{v1}\t{v2}\t" + "\t".join(f"{x['fk']:.5e}\t{x['rect']:.5e}\t{x['rectfree']:.5e}\t{x['level']:.5e}\t{x['inside_fk']:.3f}\t{x['border']:.4f}\t{x['rect_wh']}\t{x['rectfree_whc']}\t{x['ext']}\t{x['p2']:.5e}\t{x['ell']:.5e}" for x in res)
        print(line, flush=True)
        with open(OUT, 'a') as f: f.write(line + '\n')
