"""Q1b-B: completion model for E of non-table pool members, validation, and whole-pool rank-retention probabilities."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
import t2lib

D = t2lib.load()
rng = np.random.default_rng(7)
nC = len(D)


def fe_fit(mask_fn, basis):
    """pooled fit Y = a_c + sum_j b_j basis_j(S) on rows chosen by mask_fn; returns coefs, per-composite offsets, residuals list"""
    X, Yv, G = [], [], []
    for ci, d in enumerate(D):
        m = mask_fn(d)
        B = basis(-d['s'][m])
        X.append(B)
        Yv.append(d['lnE'][m])
        G.append(np.full(m.sum(), ci))
    G = np.concatenate(G)
    Xc, Yc = [], []
    off = np.zeros(nC)
    # within transformation
    Xm = [x - x.mean(0) for x in X]
    Ym = [y - y.mean() for y in Yv]
    Xa, Ya = np.vstack(Xm), np.concatenate(Ym)
    b = np.linalg.lstsq(Xa, Ya, rcond=None)[0]
    for ci in range(nC):
        off[ci] = Yv[ci].mean() - X[ci].mean(0) @ b
    res = [Yv[ci] - off[ci] - X[ci] @ b for ci in range(nC)]
    return b, off, res


lin = lambda S: (S - 30.0)[:, None] * -1.0 * -1.0   # S = -s; centre at -30 -> use (S+30)
lin = lambda S: (S + 30.0)[:, None]
quad = lambda S: np.c_[(S + 30.0), (S + 30.0) ** 2]
rand = lambda d: d['kind'] == 'random'
allm = lambda d: np.ones(len(d['kind']), bool)
topm = lambda d: d['kind'] == 'top'

out = []
print('=== validation: fit on the random-20 stratum only, predict the top-60 stratum (both linear and quadratic in S) ===')
for name, basis in (('linear', lin), ('quadratic', quad)):
    b, off, res = fe_fit(rand, basis)
    rsd = np.concatenate(res)
    print('-- %s fit on random 480: coef %s, residual sd %.4f (dof corrected %.4f)' % (name, np.round(b, 4), rsd.std(), np.sqrt((rsd ** 2).sum() / (len(rsd) - nC - len(b)))))
    mean_diff, best_diff, best_sim_sd = [], [], []
    for ci, d in enumerate(D):
        m = topm(d)
        S = -d['s'][m]
        pred = off[ci] + basis(S) @ b
        # the offset is estimated from 20 points: its se is sd/sqrt(20); account for it in the predicted spread by redrawing
        mean_diff.append(d['lnE'][m].mean() - pred.mean())
        sims = []
        for _ in range(400):
            o = off[ci] + rng.normal(0, rsd.std() / np.sqrt(20))
            e = rng.choice(rsd, m.sum())
            sims.append((o + basis(S) @ b - off[ci] * 0 + e - 0).max() if False else (o + (basis(S) @ b) + e).max())
        best_diff.append(d['lnE'][m].max() - np.mean(sims))
        best_sim_sd.append(np.std(sims))
    md, bd = np.array(mean_diff), np.array(best_diff)
    print('   observed - predicted mean Y over top 60: %.4f +- %.4f (se over 24)' % (md.mean(), md.std(ddof=1) / np.sqrt(nC)))
    print('   observed - predicted max Y over top 60:  %.4f +- %.4f ; composite sd of simulated max %.4f' % (bd.mean(), bd.std(ddof=1) / np.sqrt(nC), np.mean(best_sim_sd)))

print()
print('=== fit on all 80 (linear, quadratic, piecewise) and residual structure by S bin ===')
for name, basis in (('linear', lin), ('quadratic', quad)):
    b, off, res = fe_fit(allm, basis)
    rsd = np.concatenate(res)
    print('-- %s: coef %s, resid sd %.4f' % (name, np.round(b, 4), rsd.std()))
b, off, res = fe_fit(allm, lin)
Sall = np.concatenate([-d['s'] for d in D])
rall = np.concatenate(res)
edges = [-28.0, -28.7, -29.5, -30.5, -32, -34, -40]
for lo, hi in zip(edges[:-1], edges[1:]):
    mm = (Sall <= lo) & (Sall > hi)
    if mm.sum() > 3:
        print('  S in (%.1f,%.1f]: n=%4d  mean resid %+.4f  sd %.4f' % (hi, lo, mm.sum(), rall[mm].mean(), rall[mm].std()))
print('local slopes dY/dS: top-60 only (within-composite FE):', np.round(fe_fit(topm, lin)[0], 4), ' random only:', np.round(fe_fit(rand, lin)[0], 4))
np.save(os.path.join(t2lib.OUT, 'raw', 'comp_model.npy'), dict(b_all=fe_fit(allm, lin)[0], off=fe_fit(allm, lin)[1], res=np.concatenate(fe_fit(allm, lin)[2])), allow_pickle=True)
