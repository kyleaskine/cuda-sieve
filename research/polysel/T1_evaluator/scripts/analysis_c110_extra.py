#!/usr/bin/env python3
"""Extra summaries for 'analysis c110' (all computed from the same table; none enters the pre-registered decision).
(a) paired differences vs P1 on unique relations and on Kendall tau, with SE; sign test on the regret differences;
(b) bootstrap over composites (10000 resamples, seed fixed) of the paired regret difference vs P1;
(c) baselines: expected regret of a random pick among the top 15 by E, and among all 20 measured;
(d) P4 and the fallback: composites/candidates where the gamma fallback was used; P4 regret restricted to candidates with the fit;
(e) MODELLED sample-sieve noise: log-normal noise of sd s added to the measured spu of the top-k candidates, Monte Carlo 4000 draws.
usage: python3 -I analysis_c110_extra.py [--union]"""
import argparse, math, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_c110 as an


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--union', action='store_true'); a = ap.parse_args()
    comps = an.load(a.union)
    an.add_p8(comps)
    ids = sorted(comps)
    meas = {c: [x for x in comps[c] if x['spu']] for c in ids}
    P = ['P2', 'P3', 'P4', 'P5', 'P8', 'P9a', 'P9b', 'P6']
    reg = {p: np.array([an.regret(meas[c], p)[0] for c in ids]) for p in ['P1'] + P}
    regu = {p: np.array([an.regret(meas[c], p, 'uni')[0] for c in ids]) for p in ['P1'] + P}
    tau = {p: np.array([an.tau(meas[c], p) for c in ids]) for p in ['P1'] + P}
    tau15 = {p: np.array([an.tau(meas[c], p, 15) for c in ids]) for p in ['P1'] + P}
    n = len(ids)
    se = lambda v: np.std(v, ddof=1) / math.sqrt(len(v))
    print('(a) paired differences vs P1 (mean, SE, t) over %d composites' % n)
    print('%-5s %-26s %-26s %-26s %-26s %-14s' % ('pred', 'regret spu diff (pts)', 'regret unique diff (pts)', 'tau diff (20)', 'tau diff (top15)', 'sign test p (spu)'))
    for p in P:
        cols = []
        for A, B in ((reg[p], reg['P1']), (regu[p], regu['P1']), (tau[p], tau['P1']), (tau15[p], tau15['P1'])):
            d = A - B
            cols.append('%+7.3f (%5.3f) [%+5.2f]' % (d.mean(), se(d), d.mean() / se(d) if se(d) > 0 else float('nan')))
        d = reg[p] - reg['P1']
        nb, nw = int((d < -1e-9).sum()), int((d > 1e-9).sum())
        pv = stats.binomtest(nb, nb + nw, 0.5).pvalue if nb + nw else float('nan')
        print('%-5s %-26s %-26s %-26s %-26s %d better / %d worse, p=%.3f' % ((p,) + tuple(cols) + (nb, nw, pv)))
    print('\n(b) bootstrap over composites, paired regret difference vs P1 (percentile 95%% interval of the mean difference)')
    rng = np.random.default_rng(20261208)
    for p in P:
        d = reg[p] - reg['P1']
        bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
        print('  %-4s mean %+.2f  95%% CI [%+.2f, %+.2f]  P(mean diff < 0) = %.3f' % (p, d.mean(), *np.percentile(bs, [2.5, 97.5]), (bs < 0).mean()))
    print('\n(c) baselines (regret = percent over the best measured of the composite)')
    rnd15 = [np.mean([x['spu'] for x in meas[c] if x['E_rank'] <= 15]) / min(x['spu'] for x in meas[c]) * 100 - 100 for c in ids]
    rnd20 = [np.mean([x['spu'] for x in meas[c]]) / min(x['spu'] for x in meas[c]) * 100 - 100 for c in ids]
    print('  random pick among the top 15 by E: %.2f (SE %.2f);  random pick among all measured: %.2f (SE %.2f);  P1 pick: %.2f (SE %.2f)' % (
        np.mean(rnd15), se(rnd15), np.mean(rnd20), se(rnd20), reg['P1'].mean(), se(reg['P1'])))
    rk = [an.regret(meas[c], 'P1')[1]['E_rank'] for c in ids]
    print('  P1 pick E_rank: all 1 =', all(r == 1 for r in rk))
    best_rank = [min(meas[c], key=lambda x: x['spu'])['E_rank'] for c in ids]
    print('  E_rank of the measured-best candidate per composite: mean %.2f, values %s' % (np.mean(best_rank), sorted(best_rank)))
    print('  P1 regret, composites with regret 0: %d / %d; max regret %.2f' % (int((reg['P1'] < 1e-9).sum()), n, reg['P1'].max()))
    print('\n(d) P4 per-composite regret vs P1 (spu), and E-rank of the picks')
    for i, c in enumerate(ids):
        p4 = an.regret(meas[c], 'P4')[1]; p1 = an.regret(meas[c], 'P1')[1]
        print('  %s P1 %.2f  P2 %.2f  P4 %.2f  P5 %.2f  P8 %.2f   P4 pick E_rank %2d, P2 pick %2d, P5 pick %2d, best-measured E_rank %2d' % (
            c, reg['P1'][i], reg['P2'][i], reg['P4'][i], reg['P5'][i], reg['P8'][i], p4['E_rank'], an.regret(meas[c], 'P2')[1]['E_rank'],
            an.regret(meas[c], 'P5')[1]['E_rank'], best_rank[i]))
    print('\n(e) MODELLED: sample-sieve with multiplicative log-normal noise sd s on the measured spu of the top-k candidates (4000 draws per composite)')
    rng = np.random.default_rng(7)
    print('%-5s %-3s ' % ('pred', 'k') + ' '.join('s=%-5s' % s for s in ('0', '0.3%', '1%', '2%', '3%', '5%', '8%')))
    for p in ('P1', 'P4'):
        for k in (1, 2, 3, 5, 10):
            row = []
            for s in (0, 0.003, 0.01, 0.02, 0.03, 0.05, 0.08):
                tot = []
                for c in ids:
                    M = meas[c]; best = min(x['spu'] for x in M)
                    top = sorted(M, key=lambda x: -x[p])[:k]
                    sp = np.array([x['spu'] for x in top])
                    if s == 0 or k == 1:
                        picks = np.full(1, sp[np.argmin(sp)]) if k > 1 else sp[:1]
                    else:
                        noisy = sp[None, :] * np.exp(rng.normal(0, s, (4000, k)))
                        picks = sp[np.argmin(noisy, axis=1)]
                    tot.append(100 * (picks.mean() / best - 1))
                row.append('%5.2f' % np.mean(tot))
            print('%-5s %-3d ' % (p, k) + '   '.join(row))


if __name__ == '__main__':
    main()
