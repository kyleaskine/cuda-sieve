"""Q1: rho, rank retention, rho2. Pre-registered in notes.md. Output: raw/q1.txt (stdout)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import t2lib

D = t2lib.load()
rng = np.random.default_rng(20261209)


def wcorr(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    c = (w * (x - mx) * (y - my)).sum()
    return c / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum())


def wrank(y, w):
    """weighted mid-rank (ECDF) of y"""
    o = np.argsort(y, kind='stable')
    cw = np.cumsum(w[o])
    mid = (cw - 0.5 * w[o]) / w.sum()
    r = np.empty(len(y))
    r[o] = mid
    return r


def ms(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return '%.3f +- %.3f (n=%d)' % (v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v))


print('=== 1a: rho between size score S=-s and Y (ln E | -ropt_exp_E), per composite, mean +- se over composites ===')
res = {}
for ytag in ('lnE', 'rE'):
    rows = {k: [] for k in ('sp_top', 'pe_top', 'sp_rnd', 'pe_rnd', 'sp_ht', 'pe_ht', 'sp_all', 'pe_all')}
    for d in D:
        Y = d[ytag] if ytag == 'lnE' else -d[ytag]
        S = -d['s']
        ok = ~np.isnan(Y)       # ropt_exp_E is missing for 164 of 1920 lines (not printed by ropt); those lines are dropped for Y'
        top, rnd = (d['kind'] == 'top') & ok, (d['kind'] == 'random') & ok
        Y, S = np.where(ok, Y, 0.0), S
        rows['sp_top'].append(stats.spearmanr(S[top], Y[top])[0])
        rows['pe_top'].append(stats.pearsonr(S[top], Y[top])[0])
        rows['sp_rnd'].append(stats.spearmanr(S[rnd], Y[rnd])[0])
        rows['pe_rnd'].append(stats.pearsonr(S[rnd], Y[rnd])[0])
        k = top | rnd
        w = np.where(top, 1.0, (d['N'] - 60) / max(1, rnd.sum()))[k]
        xr = -d['idx'].astype(float)[k]                    # pool-wide size rank (exact), larger = better
        rows['sp_ht'].append(wcorr(xr, wrank(Y[k], w), w))
        rows['pe_ht'].append(wcorr(S[k], Y[k], w))
        rows['sp_all'].append(stats.spearmanr(S[k], Y[k])[0])
        rows['pe_all'].append(stats.pearsonr(S[k], Y[k])[0])
    res[ytag] = rows
    print('-- Y = %s' % ('ln E (common evaluator)' if ytag == 'lnE' else '-ropt_exp_E (CADO log score)'))
    for k, lab in (('sp_top', 'Spearman top-60 census (range-restricted)'), ('pe_top', 'Pearson   top-60 census'),
                   ('sp_rnd', 'Spearman random-20 (unbiased for ranks 61..N)'), ('pe_rnd', 'Pearson   random-20'),
                   ('sp_ht', 'Spearman HT-weighted pool-wide (headline)'), ('pe_ht', 'Pearson   HT-weighted pool-wide (headline)'),
                   ('sp_all', 'Spearman unweighted all 80 (NOT valid for pool; label only)'), ('pe_all', 'Pearson   unweighted all 80 (label only)')):
        v = np.array(rows[k])
        print('  %-62s %s   composites with rho<0: %d, rho<0.3: %d' % (lab, ms(v), (v < 0).sum(), (v < 0.3).sum()))

print()
print('=== 1b-A: design-exact within the top-60 stratum: size rank (1..60) of the E-best, P[<= x% of 60] ===')
rk_best, rk_top3, rk12 = [], [], []
for d in D:
    top = d['kind'] == 'top'
    Y, ix = d['lnE'][top], d['idx'][top]
    o = np.argsort(-Y)
    rk_best.append(ix[o[0]] + 1)
    rk_top3.append(ix[o[:3]] + 1)
    drv = d['in_drv']
    Yd, ixd = d['lnE'][drv], d['idx'][drv]
    rk12.append(ixd[np.argmax(Yd)] + 1)
rk_best = np.array(rk_best)
rk_top3 = np.array(rk_top3)
rk12 = np.array(rk12)
print('size rank of the E-best of the top 60, per composite:', sorted(rk_best.tolist()))
print('median %.1f, mean %.1f' % (np.median(rk_best), rk_best.mean()))


def bootci(fn, B=2000):
    n = len(D)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(v, [2.5, 97.5])


for x in (5, 10, 20, 50):
    t = x / 100 * 60
    p1 = (rk_best <= t)
    any3 = (rk_top3 <= t).any(1)
    fr3 = (rk_top3 <= t).mean(1)
    ci1 = bootci(lambda i: p1[i].mean())
    ci3 = bootci(lambda i: any3[i].mean())
    print('x=%2d%% of 60 (size rank <= %4.1f): P[E-best in]=%.3f [%.3f,%.3f]  P[any of E-top-3 in]=%.3f [%.3f,%.3f]  mean fraction of E-top-3 in=%.3f'
          % (x, t, p1.mean(), ci1[0], ci1[1], any3.mean(), ci3[0], ci3[1], fr3.mean()))
print('driver set (best 12 by size): size rank of the E-best of those 12:', sorted(rk12.tolist()))
for k in (1, 2, 3, 4, 6, 8):
    p = (rk12 <= k)
    print('  P[E-best of driver 12 is within the best %d by size] = %.3f [%.3f,%.3f]' % (k, p.mean(), *bootci(lambda i: p[i].mean())))
print()
print('=== 1b-A2: how often does a random-stratum candidate (rank > 60) beat the E-best of the top 60? (HT-unbiased share of the rest) ===')
cnt, n_r = 0, 0
for d in D:
    top, rnd = d['kind'] == 'top', d['kind'] == 'random'
    b = d['lnE'][top].max()
    cnt += (d['lnE'][rnd] > b).sum()
    n_r += rnd.sum()
print('random draws beating the top-60 best: %d of %d' % (cnt, n_r))
# rank of the random draws among top-60 Ys: share above the median / 10th best of the top 60
for q in (1, 3, 6, 12, 30):
    c = 0
    for d in D:
        top, rnd = d['kind'] == 'top', d['kind'] == 'random'
        thr = np.sort(d['lnE'][top])[::-1][q - 1]
        c += (d['lnE'][rnd] >= thr).sum()
    print('  share of random draws with Y >= the %d-th best of the top 60: %d/%d = %.4f -> about %.1f of ~3550 rest candidates per composite' % (q, c, n_r, c / n_r, c / n_r * 3550))

print()
print('=== 1c: rho2, yield vs E (20 yields per composite: top15 by E + rand5 of the other 65) ===')
rows = {k: [] for k in ('sp', 'pe', 'sp_ht', 'pe_ht', 'slope', 'resid', 'sp_S')}
Xs, Ys, G = [], [], []
best_is_best, regret = [], []
for ci, d in enumerate(D):
    m = d['ykind'] != ''
    Y, Z, S = d['lnE'][m], -d['lsec'][m], -d['s'][m]
    kind = d['ykind'][m]
    rows['sp'].append(stats.spearmanr(Y, Z)[0])
    rows['pe'].append(stats.pearsonr(Y, Z)[0])
    w = np.where(kind == 'top15', 1.0, 65 / 5.0)
    rows['pe_ht'].append(wcorr(Y, Z, w))
    rows['sp_ht'].append(wcorr(wrank(Y, w), wrank(Z, w), w))
    sl, ic, r, p, se = stats.linregress(Y, -Z)         # ln(sec/urel) on ln E
    rows['slope'].append(sl)
    rows['resid'].append(np.std(-Z - (ic + sl * Y), ddof=2))
    rows['sp_S'].append(stats.spearmanr(S, Z)[0])
    Xs.append(Y - Y.mean())
    Ys.append(-Z - (-Z).mean())
    best_is_best.append(np.argmax(Y) == np.argmax(Z))
    regret.append(np.exp(-Z[np.argmax(Y)]) / np.exp(-Z[np.argmax(Z)]) - 1)
Xs, Ys = np.concatenate(Xs), np.concatenate(Ys)
gam = np.polyfit(Xs, Ys, 1)[0]
resid = Ys - gam * Xs
seg = np.sqrt((resid ** 2).sum() / (len(Xs) - len(D) - 1) / (Xs ** 2).sum())
print('Spearman(lnE, yield)      per composite: %s' % ms(rows['sp']))
print('Pearson (lnE, yield)      per composite: %s' % ms(rows['pe']))
print('HT-weighted Pearson/Spearman           : %s / %s' % (ms(rows['pe_ht']), ms(rows['sp_ht'])))
print('Spearman(size score S, yield)          : %s' % ms(rows['sp_S']))
print('slope d ln(sec/urel)/d lnE per composite: %s ; pooled fixed-effect gamma_hat = %.3f +- %.3f (sec/urel falls with E: gamma = %.3f)' % (ms(rows['slope']), gam, seg, -gam))
print('residual sd of ln(sec/urel) after the E fit (per composite mean): %s' % ms(rows['resid']))
bb = np.array(best_is_best)
rg = np.array(regret)
print('P[E-best of the 20 is the yield-best of the 20] = %.3f; regret of the E-best vs the yield-best of the 20 (sec/urel): mean %.4f +- %.4f, max %.4f' % (bb.mean(), rg.mean(), rg.std(ddof=1) / np.sqrt(len(rg)), rg.max()))
np.save(os.path.join(t2lib.OUT, 'raw', 'q1_rows.npy'), {k: np.array(v) for k, v in rows.items()}, allow_pickle=True)
