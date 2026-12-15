"""Q2: effort-to-E curve by subsampling (ad files and candidates), tail fits, dependence on ad. Output raw/q2.txt"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import t2lib
from model import Law

D = t2lib.load()
nC = len(D)
rng = np.random.default_rng(23)
R = 200
LAWS = [Law([x for j, x in enumerate(D) if j != ci]) for ci in range(nC)]


def completion(ci):
    """returns a function y(indices) giving observed lnE where in the table, and per-call imputed draws elsewhere; plus observed mask"""
    d = D[ci]
    known = np.full(d['N'], np.nan)
    known[d['idx']] = d['lnE']
    off = LAWS[ci].offset(-d['s'], d['lnE'])
    return known, off


def best_of_topk(ci, sel, k, known, off):
    """sel: array of pool indices (sorted by size rank = ascending index). take first k, return best Y and number imputed"""
    d = D[ci]
    top = np.sort(sel)[:k]
    y = known[top].copy()
    m = np.isnan(y)
    if m.any():
        y[m] = LAWS[ci].draw(-d['s_all'][top[m]], off, rng)
    return y.max(), m.sum()


fr_list = [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
print('=== Q2: effort curve. Y = ln E of the best of the driver policy (root-optimise the best k=12 by size score of the subsample). Paired differences vs the full pool (f=1, exact). ===')
for mode in ('files', 'cands'):
    print('--- subsampling unit: %s' % ('ad work-unit files (cluster, without replacement)' if mode == 'files' else 'individual candidates (without replacement)'))
    tab = {}
    for f in fr_list:
        dif, dif60, difS, shr, effs = [], [], [], [], []
        for ci, d in enumerate(D):
            known, off = completion(ci)
            N = d['N']
            files = np.unique(d['ad_all'])
            base, _ = best_of_topk(ci, np.arange(N), 12, known, off)
            ys, y60, ss, im, ef = [], [], [], [], []
            for _ in range(R):
                if mode == 'files':
                    nf = max(1, int(round(f * len(files))))
                    ch = rng.choice(files, nf, replace=False)
                    sel = np.flatnonzero(np.isin(d['ad_all'], ch))
                else:
                    sel = np.sort(rng.choice(N, int(round(f * N)), replace=False))
                y, n_imp = best_of_topk(ci, sel, 12, known, off)
                y6, _ = best_of_topk(ci, sel, 60, known, off)
                ys.append(y - base)
                y60.append(y6 - base)
                ss.append(-(d['s_all'][sel].min()) + (d['s_all'][0]))   # best size score loss vs full
                im.append(n_imp / 12)
                ef.append(len(sel) / N)
            dif.append(np.mean(ys))
            dif60.append(np.mean(y60))
            difS.append(np.mean(ss))
            shr.append(np.mean(im))
            effs.append(np.mean(ef))
        tab[f] = (np.array(dif), np.array(dif60), np.array(difS), np.mean(shr), np.mean(effs))
        a = tab[f][0]
        print('  f=%.2f eff=%.3f  mean lnE_best(k=12) - lnE_best(full) = %+.4f +- %.4f ; k=60: %+.4f ; best size-score loss (exp_E units) %.3f ; share of ropted imputed %.3f ; composites worse: %d'
              % (f, tab[f][4], a.mean(), a.std(ddof=1) / np.sqrt(nC), tab[f][1].mean(), tab[f][2].mean(), tab[f][3], (a < 0).sum()))
    # eps: slope of dlnE vs ln(eff) pooled, with per-composite regression, se over composites
    for lab, fs in (('imputed share < 0.10 (primary)', [f for f in fr_list if tab[f][3] < 0.10]), ('all f', fr_list)):
        sl = []
        for ci in range(nC):
            x = np.log([tab[f][4] for f in fs])
            y = np.array([tab[f][0][ci] for f in fs])
            sl.append(np.polyfit(x, y, 1)[0])
        sl = np.array(sl)
        print('  eps = d lnE/d ln(effort), %s, f in %s: %.4f +- %.4f (se over composites); per 3x: +%.2f%% ; per 10x +%.2f%%' %
              (lab, fs, sl.mean(), sl.std(ddof=1) / np.sqrt(nC), 100 * (3 ** sl.mean() - 1), 100 * (10 ** sl.mean() - 1)))
    # slope between f=0.3 and f=1 and between 0.5 and 1
    for f0 in (0.3, 0.5, 0.7):
        v = tab[f0][0]
        e = -v / np.log(tab[f0][4])         # dif = lnE(f0)-lnE(1) = -eps * ln(1/f0)
        e = -(v) / np.log(1.0 / tab[f0][4])
        print('  two-point eps (f=%.1f -> 1): %.4f +- %.4f  => per 3x +%.2f%%' % (f0, e.mean(), e.std(ddof=1) / np.sqrt(nC), 100 * (3 ** e.mean() - 1)))

print()
print('=== Murphy-type exponential tail of the SIZE score over the whole pool (all candidates known) ===')
print('excess e = s_u - s (s lower better) over a threshold u at the best q-fraction of the pool; MLE rate b = 1/mean(e); Murphy 1999: b = 5.92 per unit of his E~ (155-digit class)')
for q in (0.01, 0.02, 0.05, 0.10, 0.20):
    bs = []
    for d in D:
        k = max(10, int(q * d['N']))
        sv = d['s_all'][:k]
        u = d['s_all'][k]
        e = u - sv
        bs.append(1.0 / e.mean())
    bs = np.array(bs)
    print('  top %4.0f%% (n about %4d): b_s = %.2f +- %.2f (mean over composites, se)' % (100 * q, q * 3630, bs.mean(), bs.std(ddof=1) / np.sqrt(nC)))
b_s = None
sl_top = np.array([np.polyfit(-d['s'][d['kind'] == 'top'], d['lnE'][d['kind'] == 'top'], 1)[0] for d in D])
print('slope of lnE on S in the top-60 stratum (per composite): %.3f +- %.3f ; Y-per-S across the full range from the completion law: see model.py' % (sl_top.mean(), sl_top.std(ddof=1) / np.sqrt(nC)))
for q in (0.02, 0.05, 0.10):
    bs = np.array([1.0 / (d['s_all'][int(max(10, q * d['N']))] - d['s_all'][:int(max(10, q * d['N']))]).mean() for d in D])
    print('  predicted dlnE per 3x if tail exponential at top %.0f%% and Y moves with slope %.3f per S: %.2f%% (size-score gain per 3x = ln3/b_s = %.3f)' %
          (100 * q, sl_top.mean(), 100 * (np.exp(sl_top.mean() * np.log(3) / bs.mean()) - 1), np.log(3) / bs.mean()))
print('Murphy: ln3/5.92 = %.3f E~ units; his 12 percent yield per unit => +%.2f%% yield per 3x' % (np.log(3) / 5.92, 100 * (1.12 ** (np.log(3) / 5.92) - 1)))

print()
print('=== dependence on ad within the window (work-unit files in ad order; 2 ads per file) ===')
print('file_start  mean #cands  mean #in top-60  mean #in top-360  mean best s in file  mean lnE of table cands in file (top stratum)')
starts = sorted(set(np.concatenate([np.unique(d['ad_all']) for d in D])))
for st in starts:
    nc, n60, n360, bs, ym = [], [], [], [], []
    for d in D:
        m = d['ad_all'] == st
        if m.sum() == 0:
            continue
        nc.append(m.sum())
        n60.append((d['ad_all'][:60] == st).sum())
        n360.append((d['ad_all'][:360] == st).sum())
        bs.append(d['s_all'][m].min())
        mm = (d['ad_all'][d['idx']] == st) & (d['kind'] == 'top')
        if mm.any():
            ym.append((d['lnE'][mm] - d['lnE'][d['kind'] == 'top'].mean()).mean())
    print('  %5d       %6.1f       %5.2f         %5.1f           %.2f              %+.4f  (n comps %d)' % (st, np.mean(nc), np.mean(n60), np.mean(n360), np.mean(bs), np.mean(ym) if ym else np.nan, len(nc)))
