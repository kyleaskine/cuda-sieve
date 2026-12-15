"""Leave-one-composite-out validation of the completion law, then whole-pool P[E-best in best x% by size] (model-based)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t2lib
from model import Law, basis

D = t2lib.load()
nC = len(D)
rng = np.random.default_rng(11)

full = Law(D)
print('full-fit: slopes (S+30, hinge knots %s) = %s ; log-sd coef = %s ; resid sd %.4f' % (__import__('model').KNOTS, np.round(full.b, 4), np.round(full.c, 3), full.res_sd))
print('sd(S) at S=-27,-28.5,-30,-32,-35: ', np.round(full.sd(np.array([-27, -28.5, -30, -32, -35.0])), 4))
z = full.z
from scipy import stats
print('standardised residual law: sd %.3f skew %.3f excess kurt %.3f ; upper quantiles 99%% %.2f 99.9%% %.2f (gauss 2.33 3.09)' % (z.std(), stats.skew(z), stats.kurtosis(z), np.quantile(z, .99), np.quantile(z, .999)))

# LOCO: for held-out composite c, law fitted without c; offset from c's own 80 points (as in-sample policy would know it only for ropted ones; here for validation of shape)
print()
print('=== LOCO validation: model fitted on 23 composites predicts the held-out one ===')
mean_res_top, mean_res_rnd, max_diff = [], [], []
obs_cnt = {q: 0 for q in (1, 3, 6, 12, 30)}
exp_cnt = {q: 0.0 for q in (1, 3, 6, 12, 30)}
for ci, d in enumerate(D):
    L = Law([x for j, x in enumerate(D) if j != ci])
    S = -d['s']
    off = L.offset(S, d['lnE'])
    top, rnd = d['kind'] == 'top', d['kind'] == 'random'
    mean_res_top.append((d['lnE'][top] - off - L.mean(S[top])).mean())
    mean_res_rnd.append((d['lnE'][rnd] - off - L.mean(S[rnd])).mean())
    # simulated best of top 60 vs observed
    sims = [(off + L.mean(S[top]) + L.sd(S[top]) * rng.choice(L.z, top.sum())).max() for _ in range(300)]
    max_diff.append(d['lnE'][top].max() - np.mean(sims))
    # counts of random draws above the q-th best of the top 60 (observed vs model expectation under random draws of S from the pool's rest)
    srt = np.sort(d['lnE'][top])[::-1]
    rest = -d['s_all'][60:]
    for q in obs_cnt:
        obs_cnt[q] += (d['lnE'][rnd] >= srt[q - 1]).sum()
        # expected number among 20 random draws = 20 * P over the rest of the pool of Y >= thr
        p = 0.0
        sub = rng.choice(len(rest), 400, replace=False)
        sz = rng.choice(L.z, (len(sub), 40))
        yy = off + L.mean(rest[sub])[:, None] + L.sd(rest[sub])[:, None] * sz
        p = (yy >= srt[q - 1]).mean()
        exp_cnt[q] += 20 * p
for nm, v in (('mean(Y_obs - pred) top-60', mean_res_top), ('mean(Y_obs - pred) random-20', mean_res_rnd), ('observed max - simulated mean max (top-60)', max_diff)):
    v = np.array(v)
    print('  %-46s %+.4f +- %.4f' % (nm, v.mean(), v.std(ddof=1) / np.sqrt(nC)))
print('  random draws at or above the q-th best of the composite top 60 (24 composites x 20 draws): observed vs model-expected')
for q in obs_cnt:
    print('    q=%2d: observed %3d  expected %.1f' % (q, obs_cnt[q], exp_cnt[q]))

# whole-pool P[E-best (top-3) of the completed pool lies in the best x% by size]
print()
print('=== 1b-B model-based whole-pool: P[E-best of the whole pool is in the best x% by size] (completed pool, 200 completions per composite, LOCO law) ===')
res = {x: [] for x in (1, 2, 5, 10, 20, 50)}
res3 = {x: [] for x in res}
fr3 = {x: [] for x in res}
bestrank = []
share_rest = []
for ci, d in enumerate(D):
    L = Law([x for j, x in enumerate(D) if j != ci])
    S_all = -d['s_all']
    N = d['N']
    off = L.offset(-d['s'], d['lnE'])
    known = np.full(N, np.nan)
    known[d['idx']] = d['lnE']
    hit = {x: 0 for x in res}
    hit3 = {x: 0 for x in res}
    fr = {x: 0.0 for x in res}
    br = []
    inrest = 0
    R = 200
    for _ in range(R):
        Y = known.copy()
        miss = np.isnan(Y)
        Y[miss] = L.draw(S_all[miss], off, rng)
        o = np.argsort(-Y)[:3]
        br.append(o[0] + 1)
        inrest += (o[0] >= 60)
        for x in hit:
            t = x / 100 * N
            hit[x] += (o[0] + 1 <= t)
            hit3[x] += ((o + 1) <= t).any()
            fr[x] += ((o + 1) <= t).mean()
    for x in res:
        res[x].append(hit[x] / R)
        res3[x].append(hit3[x] / R)
        fr3[x].append(fr[x] / R)
    bestrank.append(np.median(br))
    share_rest.append(inrest / R)
B = 2000
for x in res:
    for lab, arr in (('top-1', res[x]), ('any of top-3', res3[x]), ('mean frac of top-3', fr3[x])):
        a = np.array(arr)
        bs = [a[rng.integers(0, nC, nC)].mean() for _ in range(B)]
        print('x=%2d%% of pool (about %4d cands): %-20s %.3f [%.3f, %.3f]' % (x, x * 36, lab, a.mean(), *np.percentile(bs, [2.5, 97.5])))
a = np.array(share_rest)
print('P[pool E-best has size rank > 60] (model-based): %.3f +- %.3f ; median size rank of pool E-best over composites: %s' % (a.mean(), a.std(ddof=1) / np.sqrt(nC), np.round(np.median(bestrank), 1)))
