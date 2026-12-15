#!/usr/bin/env python3
"""Checks for eprime.py. Run: python3 -I test_eprime.py [-v]. Prints PASS/FAIL per check (tolerances: notes.md section 0).
CPU only, a few minutes at most, one process.

Test polynomials are our own (third_party/work/polysel/runs). No third-party polynomial or number is used."""
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eprime as ep  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, *(['..'] * 4)))
RUNS = os.path.join(REPO, 'third_party', 'work', 'polysel', 'runs')
SCORE = os.path.join(REPO, 'third_party', 'cado-nfs', 'build', 'local', 'polyselect', 'score')
VERBOSE = '-v' in sys.argv
RESULTS = []

# (area, Bf, Bg) as bench/polysel/psel.py eval_params gives them (area = 2^(2I-1) qmin, Bf = 2^lpb1, Bg = 2^lpb0)
EVAL = {100: (377487360000.0, 67108864.0, 33554432.0), 110: (2013265920000.0, 134217728.0, 67108864.0),
        120: (5033164800000.0, 268435456.0, 134217728.0), 135: (50331648000000.0, 1073741824.0, 536870912.0),
        150: (402653184000000.0, 2147483648.0, 2147483648.0)}
# polynomials the polysel COMPARISON.md evaluated (cell/engine directory under RUNS)
C1_CELLS = ['c100_x1_w0/cado', 'c100_x1_w1/hyb-b', 'c100_x1_w0/ms-cpu', 'c100_x3_w0/ms-gpu', 'c110_x1_w0/cado',
            'c110_x1_w1/cado', 'c110_x1_w0/ms-cpu', 'c110_x1_w0/pool_k240', 'c120_x1_w0/cado', 'c120_x1_w2/cado',
            'c120_x1_w0/ms-gpu', 'c120_x1_w0/pool_k320', 'c135_x1_w0/cado', 'c135_x1_w1/hyb-b', 'c135_x3_w0/ms-cpu',
            'c150_x1_w0/cado', 'c150_x1_w0/ms-gpu', 'c150_x1_w0/hyb-a']

def report(cid, ok, msg):
    RESULTS.append((cid, ok))
    print('%s %s: %s' % ('PASS' if ok else 'FAIL', cid, msg), flush=True)


def own_pair():
    """Two of our own c110/c120 polynomials (name kept for the callers): 'some pair' for the checks that need one."""
    return (ep.read_poly(os.path.join(RUNS, 'c110_x1_w0', 'cado', 'nfs.poly')),
            ep.read_poly(os.path.join(RUNS, 'c120_x1_w0', 'cado', 'nfs.poly')))


# ------------------------------------------------------------------------------------------------------------- C1
def check_c1():
    if not os.path.exists(SCORE):
        print('SKIP C1: CADO score binary not found at', SCORE)
        return
    worst, n = 0.0, 0
    rows = []
    for cell in C1_CELLS:
        d = int(cell[1:4])
        area, Bf, Bg = EVAL[d]
        for fn in ('nfs.poly', 'best_common.poly'):
            path = os.path.join(RUNS, cell, fn)
            if not os.path.exists(path):
                continue
            p = ep.read_poly(path)
            for (a, bf, bg) in ((area, Bf, Bg), (area, 2.0 ** 28, 2.0 ** 25)):   # the driver's setting and an asymmetric one
                mine = ep.murphy_e(p, bf, bg, a)
                r = subprocess.run([SCORE, '-Bf', '%.1f' % bf, '-Bg', '%.1f' % bg, '-area', '%.6g' % a, path],
                                   capture_output=True, text=True)
                ref = float(r.stdout.strip().splitlines()[-1])
                dev = abs(mine / ref - 1)
                worst, n = max(worst, dev), n + 1
                rows.append((cell, fn, bf, mine, ref, dev))
    npoly = len({(c, f) for c, f, *_ in rows})
    if VERBOSE:
        for r in rows:
            print('   %-24s %-17s Bf=%.3g mine=%.5g cado=%.5g dev=%.2e' % r)
    report('C1 murphy_e vs CADO score', npoly >= 10 and worst <= 0.01,
           '%d polynomials, %d (poly,setting) pairs, max |dev| = %.2e (tolerance 1e-2; CADO prints 5 digits)' % (npoly, n, worst))


# ------------------------------------------------------------------------------------------------------------- C2
def mc_valuation(cs, p, n, seed):
    """Sample X_p = v_p(F(a,b)) for (a,b) uniform primitive mod p^K (exact Haar law on P^1(Z_p) for valuations < K)."""
    rng = np.random.default_rng(seed)
    K = int(31 * math.log(2) / math.log(p))
    m = p ** K
    a = rng.integers(0, m, n, dtype=np.int64)
    b = rng.integers(0, m, n, dtype=np.int64)
    bad = (a % p == 0) & (b % p == 0)
    while bad.any():
        a[bad] = rng.integers(0, m, int(bad.sum()), dtype=np.int64)
        b[bad] = rng.integers(0, m, int(bad.sum()), dtype=np.int64)
        bad = (a % p == 0) & (b % p == 0)
    d = len(cs) - 1
    F = np.zeros(n, dtype=np.int64)
    pa = [np.ones(n, dtype=np.int64)]
    pb = [np.ones(n, dtype=np.int64)]
    for _ in range(d):
        pa.append(pa[-1] * a % m)
        pb.append(pb[-1] * b % m)
    for i, c in enumerate(cs):
        F = (F + (c % m) * (pa[i] * pb[d - i] % m)) % m
    v = np.zeros(n, dtype=np.int64)
    pk = 1
    for _ in range(K):
        pk *= p
        v += (F % pk == 0)
    return v.astype(float)


def check_c2():
    from fractions import Fraction
    f1, f2 = own_pair()
    # (a) closed form for simple primes equals Algorithm 2 (exact), on four of our own polynomials
    real = [f1, f2] + [ep.read_poly(os.path.join(RUNS, c, 'nfs.poly')) for c in ('c100_x1_w0/cado', 'c135_x1_w0/cado')]
    nchecked, nbad = 0, 0
    for P in real:
        for p in ep.primes_upto(200):
            p = int(p)
            q = ep._classify(P.c, p)
            if q is None:
                continue
            E, V = ep.dist_valuation(P.c, p)
            Eq = Fraction(q * p, p * p - 1)
            Vq = Fraction(q * p, (p - 1) ** 2) - Eq * Eq
            nchecked += 1
            nbad += (E != Eq or V != Vq)
    report('C2a closed form == Algorithm 2 (exact Fractions)', nbad == 0 and nchecked > 100,
           '%d (poly,prime) pairs with simple roots, %d mismatches' % (nchecked, nbad))
    # (a2) generating function (independent derivation) reproduces the moments, including primes dividing the discriminant
    nmax = 0.0
    nn = 0
    for P in (f1, f2, real[2]):
        for p in (2, 3, 5, 7, 11, 13):
            eps = 1e-3
            s = np.array([math.exp(-eps), 1.0, math.exp(eps)], dtype=complex)
            g = ep.prime_gf(P.c, p, s).real
            m1 = (g[2] - g[0]) / (2 * eps)
            m2 = (g[2] - 2 * g[1] + g[0]) / eps ** 2
            E, V = ep.dist_valuation(P.c, p)
            nmax = max(nmax, abs(m1 - float(E)), abs(m2 - float(V + E * E)))
            nn += 1
    report('C2a2 moments equal derivatives of the exact generating function', nmax < 1e-4,
           '%d (poly,prime) cases, max abs deviation %.2e (finite difference eps=1e-3)' % (nn, nmax))
    # (b) Monte Carlo of the variance on polynomials with multiple roots mod p
    nonsimple = lambda P: [int(q) for q in ep.primes_upto(60) if ep._classify(P.c, int(q)) is None] + [2, 3]
    ns1, ns2 = nonsimple(f1), nonsimple(f2)
    cases = [('x^2-1215, p=3', [-1215, 0, 1], 3), ('x^3-2, p=3', [-2, 0, 0, 1], 3), ('x^3-2, p=2', [-2, 0, 0, 1], 2),
             ('9x^3+3x^2+x+4, p=3 (p | lc)', [4, 1, 3, 9], 3), ('x^2+4, p=2', [4, 0, 1], 2),
             ('c110 poly, p=%d' % ns1[0], f1.c, ns1[0]), ('c110 poly, p=%d' % ns1[1], f1.c, ns1[1]),
             ('c120 poly, p=%d' % ns2[0], f2.c, ns2[0])]
    n = 4_000_000
    ok_all, max_z, printed_max_z = True, 0.0, 0.0
    for i, (nm, cs, p) in enumerate(cases):
        x = mc_valuation(cs, p, n, seed=10 + i)
        mean, var = x.mean(), x.var()
        m4 = np.mean((x - mean) ** 4)
        se_var = math.sqrt(max(m4 - var * var, 0) / n)
        se_mean = math.sqrt(var / n)
        E, V = ep.dist_valuation(cs, p)
        Ep, Vp = ep.dist_valuation(cs, p, printed_defect=True)
        z_c = abs(float(V) - var) / se_var
        z_p = abs(float(Vp) - var) / se_var
        z_m = abs(float(E) - mean) / se_mean
        max_z = max(max_z, z_c, z_m)
        printed_max_z = max(printed_max_z, z_p)
        ok_all &= (z_c <= 3.5 and z_m <= 3.5)
        print('   %-30s MC mean %.4f var %.4f | corrected %.4f (%.1f SE) printed %.4f (%.1f SE) | mean %.4f (%.1f SE)'
              % (nm, mean, var, float(V), z_c, float(Vp), z_p, float(E), z_m))
    report('C2b corrected variance matches Monte Carlo', ok_all, '%d cases (primes 2, 3 and non-simple primes of the polynomials), %d samples each, max z = %.2f (tol 3.5)'
           % (len(cases), n, max_z))
    report('C2c printed Algorithm 1 is wrong', printed_max_z > 5, 'largest deviation of the printed variance from Monte Carlo: %.1f SE '
           '(must exceed 5)' % printed_max_z)


# ------------------------------------------------------------------------------------------------------------- C7
def check_speed():
    p = ep.read_poly(os.path.join(RUNS, 'c110_x1_w0', 'cado', 'nfs.poly'))
    area, bf, bg = EVAL[110]
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        ep.eprime(p, area, bf, bg, B=2000)
        ts.append(time.perf_counter() - t)
    med = statistics.median(ts)
    report('C7 speed of eprime (c110, B=2000, K=1000)', med < 5.0, 'median %.3f s, max %.3f s over 5 calls (limit 5 s)' % (med, max(ts)))


# ------------------------------------------------------------------------------------------------------------- C8
def mc_lp_fraction(bits, lim_bits, lpb, mfb, ns, seed):
    """Fraction of random integers in [2^(bits-1), 2^bits) that are lim-smooth times <= 2 primes in (lim, 2^lpb] with
    large-prime product <= 2^mfb; also the model mean of P(ln n)."""
    rng = np.random.default_rng(seed)
    n0 = rng.integers(2 ** (bits - 1), 2 ** bits, ns, dtype=np.int64)
    n = n0.copy()
    lim = 2 ** lim_bits
    L = 2 ** lpb
    ps = ep.primes_upto(L)
    nlarge = np.zeros(ns, dtype=np.int64)
    prod_large = np.ones(ns, dtype=np.float64)
    for p in ps:
        p = int(p)
        while True:
            m = (n % p == 0)
            if not m.any():
                break
            n = np.where(m, n // p, n)
            if p > lim:
                nlarge += m
                prod_large = np.where(m, prod_large * p, prod_large)
    useful = (n == 1) & (nlarge <= 2) & (prod_large <= 2.0 ** mfb)
    x = np.log(n0.astype(float))
    return useful.mean(), x, useful


def check_lp():
    lim = 2.0 ** 10
    f0 = ep.smooth_lp(lim, 14, 28, nlp=0)
    xs = np.linspace(20, 120, 50)
    rho = ep.dickman_rho(xs / math.log(lim))
    d0 = np.max(np.abs(f0(xs) / rho - 1))
    f2 = ep.smooth_lp(lim, 14, 28, nlp=2)
    f1 = ep.smooth_lp(lim, 14, 28, nlp=1)
    v2, v1 = f2(xs), f1(xs)
    ok_b = np.all(v2 >= rho * (1 - 1e-9)) and np.all(v2 <= 1) and np.all(np.diff(v2) <= 1e-12) and np.all(v2 >= v1 - 1e-12) and np.all(v1 >= rho)
    report('C8a/b smooth_lp structure', d0 < 1e-6 and ok_b,
           'nlp=0 vs rho: max rel diff %.1e; rho <= P1 <= P2 <= 1 and nonincreasing: %s; P2/rho at x=60,90: %.2f, %.2f'
           % (d0, ok_b, float(f2(60.0) / ep.dickman_rho(60.0 / math.log(lim))), float(f2(90.0) / ep.dickman_rho(90.0 / math.log(lim)))))
    ratios, plain = [], []
    for bits in (34, 38, 42):
        frac, x, useful = mc_lp_fraction(bits, 10, 14, 28, 100000, seed=bits)
        pred = float(np.mean(f2(x)))
        pred_rho = float(np.mean(ep.dickman_rho(x / math.log(lim))))
        ratios.append(pred / frac)
        plain.append(pred_rho / frac)
        print('   %d-bit integers, lim=2^10 lpb=14 mfb=28: empirical %.4g, model nlp=2 %.4g (ratio %.2f), plain rho(x/ln lim) %.4g (ratio %.2f)'
              % (bits, frac, pred, pred / frac, pred_rho, pred_rho / frac))
    report('C8c smooth_lp vs Monte Carlo factorisation', all(0.6 <= r <= 1.6 for r in ratios),
           'model/empirical ratios %s (tolerance [0.6, 1.6]); plain rho ratios %s' % ([round(r, 2) for r in ratios], [round(r, 2) for r in plain]))


# ------------------------------------------------------------------------------------------------------------- C9
def check_variants():
    f1, f2 = own_pair()
    area, Bf, Bg = EVAL[110]
    cuts = (3, 4, 6, 10)
    vals = {c: [ep.eprime(P, area, Bf, Bg, cut=c) for P in (f1, f2)] for c in cuts}
    mono = all(vals[a][i] <= vals[b][i] for a, b in zip(cuts, cuts[1:]) for i in range(2))
    print('   cut multiplier -> E\'1/E\'2 : ' + ', '.join('%gc: %.3f' % (c, vals[c][0] / vals[c][1]) for c in cuts))
    report('C9a cut-off variants', mono, "E' nondecreasing in the cut; ratio c110/c120: " + ', '.join('%gc %.3f' % (c, vals[c][0] / vals[c][1]) for c in cuts))
    # fallback where the chi-squared fit does not exist
    out = {}
    for fb in ('gamma', 'clamp', 'exact'):
        v, info = ep.eprime(f1, area, Bf, Bg, B=300000, fallback=fb, return_info=True)
        out[fb] = v
    ok = all(np.isfinite(v) and v > 0 for v in out.values()) and info['k'] < 0
    report('C9b fallback when k<0 (c110 poly, B=300000)', ok,
           "k=%.2f var/mean=%.2f; E' gamma %.3g, clamp %.3g, exact %.3g" % (info['k'], info['ratio_var_over_mean'], out['gamma'], out['clamp'], out['exact']))
    # exact law has the DVA mean and variance
    cs = f1.c
    ym = ep.y_moments(cs, 2000)
    t, pdf = ep.y_pdf_exact(ym, cs)
    h = t[1] - t[0]
    mass = pdf.sum() * h
    mean = (t * pdf).sum() * h
    var = (t * t * pdf).sum() * h - mean ** 2
    ok = abs(mass - 1) < 1e-3 and abs(mean / ym.EY - 1) < 0.01 and abs((var - 0.05 ** 2) / ym.VarY - 1) < 0.01
    report('C9c exact law of Y', ok, 'mass %.5f, mean %.3f vs %.3f, var %.2f vs %.2f (grid smoothing 0.05^2 removed)'
           % (mass, mean, ym.EY, var - 0.05 ** 2, ym.VarY))
    # exact law: E' stops depending on the cut-off once it is large (the fitted law does not)
    ex10 = ep.eprime(f1, area, Bf, Bg, law='exact', cut=10, nbins=4000)
    ex25 = ep.eprime(f1, area, Bf, Bg, law='exact', cut=25, nbins=4000)
    nc10 = ep.eprime(f1, area, Bf, Bg, cut=10, nbins=4000)
    nc25 = ep.eprime(f1, area, Bf, Bg, cut=25, nbins=4000)
    report('C9f exact law saturates in the cut-off', abs(ex25 / ex10 - 1) < 0.01,
           "c110 poly: exact-law E' 10c %.4g, 25c %.4g (rel diff %.1e); fitted-law 10c %.4g, 25c %.4g" % (ex10, ex25, ex25 / ex10 - 1, nc10, nc25))
    # per-side large-prime-aware version runs and differs from rho-based E' in the expected direction
    p = ep.read_poly(os.path.join(RUNS, 'c110_x1_w0', 'cado', 'nfs.poly'))
    a, bf, bg = EVAL[110]
    e_rho = ep.eprime(p, a, bf, bg)
    sf = ep.smooth_lp(2.0e6, 27, 52, 2)       # algebraic side: lim1, lpb1, mfb1 of params.c110
    sg = ep.smooth_lp(1.3e6, 26, 50, 2)       # rational side: lim0, lpb0, mfb0
    e_lp = ep.eprime(p, a, smooth_f=sf, smooth_g=sg)
    e_lp_sym = ep.eprime(p, a, smooth_f=ep.smooth_lp(1.3e6, 26, 50, 2), smooth_g=ep.smooth_lp(1.3e6, 26, 50, 2))
    report('C9d per-side large-prime version', np.isfinite(e_lp) and e_lp > 0 and e_lp != e_lp_sym,
           "c110 poly: E' rho(2^lpb) %.4g; E'_lp per-side %.4g; E'_lp with side-0 params on both sides %.4g" % (e_rho, e_lp, e_lp_sym))
    # FB-bound B (2e6 for c110 algebraic side): timing and the chi-squared existence
    t0 = time.perf_counter()
    v, info = ep.eprime(p, a, bf, bg, B=800000, fallback='gamma', return_info=True)
    dt = time.perf_counter() - t0
    report('C9e B = factor-base-size bound (8e5) runs', np.isfinite(v), "%.1f s; var/mean %.2f (chi2 fit needs <= 4), law used: %s" % (dt, info['ratio_var_over_mean'], info['law']))


def main():
    for fn in (check_c1, check_c2, check_speed, check_lp, check_variants):
        t = time.perf_counter()
        try:
            fn()
        except Exception as ex:  # report the failure, keep going
            import traceback
            traceback.print_exc()
            report(fn.__name__, False, 'exception %r' % ex)
        print('   (%s %.1f s)' % (fn.__name__, time.perf_counter() - t), flush=True)
    nfail = sum(1 for _, ok in RESULTS if not ok)
    print('%d checks, %d FAIL' % (len(RESULTS), nfail))
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
