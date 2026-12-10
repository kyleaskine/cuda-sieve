#!/usr/bin/env python3
"""Projection of GPU sieve time vs CPU/GPU post-processing for jobs too big to run here.
EVERYTHING this prints for c183/c194/snfs240/c220/AS276 is a PROJECTION (model below), not a measurement.
Calibration rows are the measured c110/c135/c143 (and c147 if filled in) points from stages.tsv/sieve_times.tsv.

  P       = pi(2^lpbr) + pi(2^lpba)                    (Legendre approximation of pi(x))
  U       = relations msieve needs, unique             (repo docs' raw targets x unique fraction)
  N       = DIM_PER_P * P   matrix dimension at first-success relation count: measured 0.0227 (c110), 0.0227 (c135),
                    0.0251 (c143), 0.0399 (c147: its 29/30 lpb is tight for the difficulty). Projections give LOW=0.024 and HIGH=0.040
  T_sieve = U * s_urel * G   s_urel = bench.final suite ms/unique relation (SUMMARY.md),
                             G = full-band / short-band cost factor, measured 1.34 (c135), 1.41 (c143), 1.13 (c147); 1.25 used
  T_la_cpu= T143 * (N/N143)^1.9 * (d/96)    msieve -t 8 (exponent from c110->c135->c143, loaded host)
  T_la_gpu= T143g * (N/N143)^2.45           only if the matrix fits in 8 GB VRAM (~6.9 B per nonzero)
  T_nc1   = 7.0e-6 s per raw relation (measured 6.5-7.1 us; mostly single-thread dedup + singleton removal)
  T_nc3   = 1.0e-4 s per matrix dimension (c135 2 dependency attempts = 295 s, c143 = 206 s)
"""
import math
def pi(x): return x / (math.log(x) - 1.08366)
def P(a, b): return pi(2.0**a) + pi(2.0**b)

DIM_LO, DIM_HI, G = 0.024, 0.040, 1.25
REF = dict(N=2.726e6, la_cpu=5469.0, la_gpu=2105.0)       # c143 Lanczos-only seconds, CPU -t 8 / GPU (measured)
VRAM_NNZ = 1.0e9                                           # ~ (8 GB - 0.4 GB) / 6.9 B per nonzero (measured 6.9-7.5)
#          name,   lpbr,lpba, raw target (docs),  uniq frac, suite ms/urel (bench.final), source of raw target
JOBS = [("c135 (meas.)", 29, 30, 50.9e6, 0.84, 0.0302, "measured"),
        ("c143 (meas.)", 30, 30, 70.3e6, 0.81, 0.0449, "measured"),
        ("c147 (meas.)", 29, 30, 57.4e6, 0.91, 0.0848, "measured"),
        ("c183",  31, 32, 350e6, 0.80, 1.2212, "Kyle's input in RESULTS finding 98 (31/32)"),
        ("c194",  32, 33, 650e6, 0.80, 2.1536, "same (32/33)"),
        ("snfs240", 32, 31, 280e6, 0.75, 0.4334, "oracle/snfs240.notes.md: 280M raw, lpb 32/31"),
        ("AS276", 33, 35, 1.671e9, 0.78, 4.7963, "completed on 1.671B raw (RESULTS finding 99)"),
        ("c220",  34, 35, 2.2e9, 0.80, 7.9763, "oracle/c220.notes.md rough 2.2B raw, unvalidated")]
def fmt(s):
    if s < 7200: return "%.0f s" % s
    if s < 3*86400: return "%.1f h" % (s/3600)
    return "%.1f d" % (s/86400)
print("job | sieve | nc1 | N(M) lo-hi | LA cpu -t8 lo-hi | LA gpu lo-hi | nc3 | CPU-post/sieve lo-hi | GPU-LA-post/sieve lo-hi | VRAM for LA (GB) lo-hi")
for name, a, b, raw, uf, s_urel, src in JOBS:
    p = P(a, b); u = raw * uf
    sieve = u * s_urel * 1e-3 * G
    nc1 = 7.0e-6 * raw
    out = []
    ns = [DIM_LO * p, DIM_HI * p]
    lac = [REF['la_cpu'] * (n / REF['N'])**1.9 for n in ns]
    lag = [REF['la_gpu'] * (n / REF['N'])**2.45 for n in ns]
    nc3 = [1.0e-4 * n for n in ns]
    cp = [(nc1 + lac[i] + nc3[i]) / sieve for i in range(2)]
    fit = [n * 96 <= VRAM_NNZ for n in ns]
    gp = [((nc1 + lag[i] + nc3[i]) / sieve) if fit[i] else float('nan') for i in range(2)]
    print("%s | %s | %s | %.1f-%.1f | %s-%s | %s-%s | %s-%s | %.2f-%.2f | %s | %.1f-%.1f" % (
        name, fmt(sieve), fmt(nc1), ns[0]/1e6, ns[1]/1e6, fmt(lac[0]), fmt(lac[1]),
        fmt(lag[0]) if fit[0] else "n/a", fmt(lag[1]) if fit[1] else "n/a", fmt(nc3[0]), fmt(nc3[1]),
        cp[0], cp[1], "%.2f-%.2f" % (gp[0], gp[1]) if fit[1] else ("%.2f-n/a" % gp[0] if fit[0] else "n/a"),
        ns[0]*96*7.0/1e9, ns[1]*96*7.0/1e9))
