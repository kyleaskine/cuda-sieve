"""Extras: rho2 rank retention (yield-best vs E rank) and the replicate-window design cost + power from T0's recorded walls."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t2lib
D = t2lib.load()
nC = len(D)
rng = np.random.default_rng(5)
print('=== rho2 rank retention: among the 15 best-E candidates with measured yield, E-rank of the yield-best ===')
rk = []
for d in D:
    m = d['ykind'] == 'top15'
    Y, Z = d['lnE'][m], -d['lsec'][m]
    order = np.argsort(-Y)
    rk.append(int(np.where(order == np.argmax(Z))[0][0]) + 1)
rk = np.array(rk)
print('E-rank (1..15) of the yield-best of the top 15 by E, per composite:', sorted(rk.tolist()))
for r in (1, 3, 5, 8):
    p = rk <= r
    bs = np.percentile([p[rng.integers(0, nC, nC)].mean() for _ in range(2000)], [2.5, 97.5])
    print('  P[yield-best is within the best %d by E (of 15)] = %.3f [%.3f, %.3f]' % (r, p.mean(), *bs))
sel = [d['ykind'] == 'rand5' for d in D]
# the 5 random: do they ever beat the top 15 in yield?
cnt = 0
for d in D:
    m1, m2 = d['ykind'] == 'top15', d['ykind'] == 'rand5'
    cnt += (-d['lsec'][m2] > (-d['lsec'][m1]).max()).sum()
print('random-5 (rank by E below the top 15 of 80) yields beating the best yield of the top 15: %d of %d' % (cnt, 5 * nC))
# gamma within the top 15 only
sl = []
for d in D:
    m = d['ykind'] == 'top15'
    sl.append(np.polyfit(d['lnE'][m], d['lsec'][m], 1)[0])
sl = np.array(sl)
print('slope d ln(sec/urel)/d ln E within the top-15-by-E only: %.3f +- %.3f (per-composite, se over 24); wide-range pooled (top15+rand5) is -0.940' % (sl.mean(), sl.std(ddof=1) / np.sqrt(nC)))

print()
print('=== replicate-window experiment: cost from T0 c110 walls ===')
st = np.array([d['comp']['wall_stage1_sopt'] for d in D]); ro = np.array([d['comp']['wall_driver_ropt'] for d in D]); rt = np.array([d['comp']['wall_ropt_table'] for d in D])
print('per window: stage 1 + size opt %.1f s (sd %.1f), driver root-opt of the top 12 %.1f s (sd %.1f) -> %.1f s per window as T0 ran it' % (st.mean(), st.std(ddof=1), ro.mean(), ro.std(ddof=1), st.mean() + ro.mean()))
w_ropt_batch24 = 15.0
for W in (3, 10, 30):
    # windows beyond the first: stage 1 for all W windows, ropt of top-12 of each window (union covers every nested level) in batches of 24 (15.0 s per batch, measured)
    n_ropt = 12 * W
    batches = int(np.ceil(n_ropt / 24))
    t_ropt = batches * w_ropt_batch24
    print('  up to %2dx: stage 1 %.0f s + root-opt of %d candidates in %d batches of 24 (T0 batch wall %.1f s) %.0f s = %.0f s = %.1f min per composite (as-if sequential, CPU)' % (W, W * st.mean(), n_ropt, batches, w_ropt_batch24, t_ropt, W * st.mean() + t_ropt, (W * st.mean() + t_ropt) / 60))
for ncomp, W in ((4, 10), (8, 30), (12, 30)):
    n_ropt = 12 * W; t = W * st.mean() + np.ceil(n_ropt / 24) * w_ropt_batch24
    print('  %2d composites x %2d windows: %.1f CPU-hours wall (no GPU, no yield sieving)' % (ncomp, W, ncomp * t / 3600))
# power: sd of window best-E. use the subsample draws at f=0.3 as a proxy for the within-composite sd of a window's best lnE (k=12), scaled; and C8's quoted 0.067 for 1x
print('window-to-window sd of ln E_best at 1x: quoted from C8 notes: 0.067 (7 dof). For eps = 0.020 (Murphy-like), 0.032 (this table), 0.066 (C8) the expected gain of the best of 30 windows over a 1x window is %.1f%%, %.1f%%, %.1f%% (power law); the sd of the per-composite 30x-minus-1x difference is about 0.067*sqrt(1+1/30)... = %.3f, so with 8 composites the se of the difference is %.3f: separation of 0.020 vs 0.032 needs gain differences of %.1f%% vs se %.1f%%.' % (
    100 * (30 ** 0.020 - 1), 100 * (30 ** 0.032 - 1), 100 * (30 ** 0.066 - 1), 0.067 * np.sqrt(1 + 1 / 30), 0.067 * np.sqrt(1 + 1 / 30) / np.sqrt(8), 100 * (30 ** 0.032 - 30 ** 0.020), 100 * 0.067 / np.sqrt(8)))
