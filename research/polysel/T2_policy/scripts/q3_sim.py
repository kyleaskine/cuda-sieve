"""Q3: policy simulation on the measured joint law. Writes raw/q3_sim.npz (per composite x draw arrays) for q3_agg.py.
Policies: b (fixed cascade over search rounds and k), c (Weitzman/Pandora sorted-stop, c1 fixed offset / c2 online offset), d (successive halving on the k0 best-E of the driver's 12).
Cost model (seconds, c110, from T0's recorded walls):
  stage 1 + size opt: 4 CADO clients run work-unit files in parallel; wall(j files) = c_start + ceil(j/4)*w_wu, w_wu = mean WU WCT of the composite, c_start = recorded wall - ceil(F/4)*w_wu.
  root optimisation: c2 = wall_ropt_table/80 per candidate. yield sample: c3 = 23.49 s per full 100000-q band, linear in the sampled share.
"""
import sys, os, glob, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t2lib
from model import Law

D = t2lib.load()
nC = len(D)
R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
COSTMODEL = sys.argv[2] if len(sys.argv) > 2 else 'quant'      # quant: ceil(j/4) rounds of w_wu; lin: proportional to the work units processed
ROPT = sys.argv[3] if len(sys.argv) > 3 else 'R1'     # R1: ropt wall linear in k (0.724 s per candidate); R2: fixed + marginal (0.139 s per candidate, fixed anchored so that k=12 costs the driver's measured ropt wall)
TAG = ('' if COSTMODEL == 'quant' else '_' + COSTMODEL) + ('' if ROPT == 'R1' else '_' + ROPT)
rng = np.random.default_rng(31415)
GAMMA = 0.94
S0, JOB = t2lib.SIEVE_S0, t2lib.JOB
C3 = 23.49
LAWS = [Law([x for j, x in enumerate(D) if j != ci]) for ci in range(nC)]
K_LIST = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 60]
ROUNDS = [1, 2, 3, 4]
M_LIST = [0.03, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 100.0]
K0_LIST = [2, 3, 4, 6, 8, 12]
T_LIST = [0.5, 1, 2, 4, 8, 16]
SIGQ = [0.2, 0.4, 0.8]
SETUP = [0.0, 1.0]


def wu_wct(cid):
    v = []
    for f in glob.glob(os.path.join(t2lib.T0, cid, 'stage1_files', '*')):
        for l in open(f):
            if l.startswith('# Stat: total phase took (WCT)'):
                v.append(float(l.split()[-1].rstrip('s')))
    return np.array(v)


# ---- measured yield model for arms without a measured yield: lsec = a_c + beta*Y + eps
Xs, Ys = [], []
for d in D:
    m = d['ykind'] != ''
    Xs.append(d['lnE'][m] - d['lnE'][m].mean())
    Ys.append(d['lsec'][m] - d['lsec'][m].mean())
Xs, Ys = np.concatenate(Xs), np.concatenate(Ys)
BETA = np.polyfit(Xs, Ys, 1)[0]
YRES = Ys - BETA * Xs
print('yield model: beta = %.3f (d ln sec/urel / d ln E), residual sd %.4f (empirical pool of %d)' % (BETA, YRES.std(), len(YRES)))

# ---- Weitzman tables
def G_table(z):
    t = np.linspace(-8, 8, 801)
    g = np.array([np.mean(np.maximum(z - tt, 0.0)) for tt in t])
    return t, g


out = {}
names = []
res_b = np.full((nC, R, len(ROUNDS), len(K_LIST)), np.nan)
imp_b = np.zeros((nC, R, len(ROUNDS), len(K_LIST)))
cost_b = np.zeros((nC, len(ROUNDS), len(K_LIST)))
res_c = np.full((nC, 2, R, len(ROUNDS), len(M_LIST)), np.nan)      # variant c1/c2
cost_c = np.zeros((nC, 2, R, len(ROUNDS), len(M_LIST)))
imp_c = np.zeros((nC, 2, R, len(ROUNDS), len(M_LIST)))
nopen_c = np.zeros((nC, 2, R, len(ROUNDS), len(M_LIST)))
Y12 = np.zeros((nC, R)); Ybase = np.zeros(nC); costB0 = np.zeros(nC)
Yall = np.zeros((nC, R))
dgain = np.full((nC, R, len(K0_LIST), len(T_LIST), len(SIGQ), len(SETUP)), np.nan)    # seconds of sieve time saved by picking the SH winner instead of the E-best (positive = better)
dcost = np.zeros((nC, R, len(K0_LIST), len(T_LIST), len(SIGQ), len(SETUP)))           # cost of sampling, full accounting
dcost_loser = np.zeros_like(dcost)
d_meas = np.zeros((nC, R, len(K0_LIST)))                                               # share of arms with measured yield
d_oracle = np.full((nC, R, len(K0_LIST)), np.nan)                                      # gain of the true best arm among the k0 (upper bound)
t0 = time.time()
stage_info = []
for ci, d in enumerate(D):
    L = LAWS[ci]
    N = d['N']
    wct = wu_wct(d['id'])
    files = np.unique(d['ad_all'])
    F = len(files)
    w_wu = wct.mean()
    wall = d['comp']['wall_stage1_sopt']
    c_start = wall - math.ceil(F / 4) * w_wu
    c2 = d['comp']['wall_ropt_table'] / 80 if ROPT == 'R1' else 0.139
    f0 = 0.0 if ROPT == 'R1' else d['comp']['wall_driver_ropt'] - 12 * c2
    if COSTMODEL == 'quant':
        stage_cost = [c_start + math.ceil(min(4 * r, F) / 4) * w_wu for r in ROUNDS]
    else:
        c_lin = wall - 0.0
        c_st = c_start + (math.ceil(F / 4) * w_wu - F * (math.ceil(F / 4) * w_wu / F))   # same fixed start
        stage_cost = [c_start + (wall - c_start) * min(4 * r, F) / F for r in ROUNDS]
    stage_info.append((F, w_wu, c_start, c2, wall, f0))
    known = np.full(N, np.nan); known[d['idx']] = d['lnE']
    S_all = -d['s_all']
    off = L.offset(-d['s'], d['lnE'])
    # training offsets for priors of policy c1/c2
    tr = [LAWS[cj] for cj in range(nC)]
    offs_tr = np.array([Law.offset(L, -x['s'], x['lnE']) for j, x in enumerate(D) if j != ci])
    off_prior, tau = offs_tr.mean(), offs_tr.std(ddof=1)
    mu_all, sg_all = L.mean(S_all), L.sd(S_all)
    tg, gg = G_table(L.z)
    # yield truth for arms
    ymeas = np.full(N, np.nan); ymeas[d['idx']] = d['lsec']
    mm = ~np.isnan(d['lsec'])
    a_c = np.mean(d['lsec'][mm] - BETA * d['lnE'][mm])
    # baselines
    B12 = known[:12]
    assert not np.isnan(B12).any()
    Ybase[ci] = B12.max()
    costB0[ci] = stage_cost[-1] + f0 + 12 * c2
    for r in range(R):
        Yp = known.copy()
        mi = np.isnan(Yp)
        Yp[mi] = L.draw(S_all[mi], off, rng)
        Yall[ci, r] = Yp.max()
        perm = rng.permutation(files)
        for ri, rr in enumerate(ROUNDS):
            j = min(4 * rr, F)
            sel = np.flatnonzero(np.isin(d['ad_all'], perm[:j]))      # ascending index = descending size quality
            for ki, k in enumerate(K_LIST):
                cost_b[ci, ri, ki] = stage_cost[ri] + f0 + k * c2
                top = sel[:k]
                res_b[ci, r, ri, ki] = Yp[top].max()
                imp_b[ci, r, ri, ki] = mi[top].mean()
            # policy c
            if r < R:
                mu, sg = mu_all[sel], sg_all[sel]
                for mi_, m in enumerate(M_LIST):
                    lam = m * GAMMA * S0
                    thr = c2 / lam
                    # solve sg*G(t) = thr -> G(t)=thr/sg ; G decreasing in t
                    tt = np.interp(-(thr / sg), -gg, tg)       # interp on decreasing g: use -g increasing
                    z0 = mu + sg * tt
                    order = np.argsort(-z0)
                    zs = z0[order]
                    ys_o = Yp[sel][order]
                    mus_o = mu[order]
                    imp_o = mi[sel][order]
                    for v in (0, 1):
                        best = -np.inf
                        n = 0
                        sres = 0.0
                        k0w = 0.09 ** 2 / (tau ** 2 + 1e-12)
                        while n < len(zs):
                            o_h = off_prior if (v == 0 or n == 0) else (sres + k0w * off_prior) / (n + k0w)
                            if n >= 1 and best >= o_h + zs[n]:
                                break
                            best = max(best, ys_o[n]); sres += ys_o[n] - mus_o[n]; n += 1
                            if n >= 400:
                                break
                        res_c[ci, v, r, ri, mi_] = best
                        cost_c[ci, v, r, ri, mi_] = stage_cost[ri] + f0 + n * c2
                        imp_c[ci, v, r, ri, mi_] = imp_o[:n].mean()
                        nopen_c[ci, v, r, ri, mi_] = n
        Y12[ci, r] = Yp[:12].max()
        # policy d: arms = best k0 by Y among the driver's 12 (observed)
        # truth of each of the 12 arms
        lt = np.where(np.isnan(ymeas[:12]), a_c + BETA * Yp[:12] + rng.choice(YRES, 12), ymeas[:12])
        ordY = np.argsort(-Yp[:12])
        for k0i, k0 in enumerate(K0_LIST):
            arms = ordY[:k0]
            tr_ = lt[arms]
            d_meas[ci, r, k0i] = (~np.isnan(ymeas[:12][arms])).mean()
            base_ln = lt[ordY[0]]
            d_oracle[ci, r, k0i] = S0 * (1 - np.exp(tr_.min() - base_ln))
            for ti, T in enumerate(T_LIST):
                for qi, sq in enumerate(SIGQ):
                    for si, su in enumerate(SETUP):
                        # successive halving, cumulative samples
                        alive = list(range(k0))
                        nr = max(1, math.ceil(math.log2(k0)))
                        est_sum = np.zeros(k0); prec_sum = np.zeros(k0)
                        cum_phi = np.zeros(k0)
                        Tsamp = max(T - k0 * su, 1e-3)
                        for rd in range(nr):
                            n_r = len(alive)
                            phi = Tsamp / nr / (n_r * C3)
                            s_sd = sq / math.sqrt(t2lib.N_Q * phi)
                            for a in alive:
                                obs = tr_[a] + rng.normal(0, s_sd)
                                est_sum[a] += obs / s_sd ** 2; prec_sum[a] += 1 / s_sd ** 2
                                cum_phi[a] += phi
                            if rd < nr - 1:
                                est = est_sum[alive] / prec_sum[alive]
                                keep = np.argsort(est)[: math.ceil(len(alive) / 2)]
                                alive = [alive[i] for i in sorted(keep)]
                        est = est_sum[alive] / prec_sum[alive]
                        win = alive[int(np.argmin(est))]
                        cost = cum_phi.sum() * C3 + k0 * su
                        win_cost = cum_phi[win] * C3 + su
                        dgain[ci, r, k0i, ti, qi, si] = S0 * (1 - np.exp(tr_[win] - base_ln))
                        dcost[ci, r, k0i, ti, qi, si] = cost
                        dcost_loser[ci, r, k0i, ti, qi, si] = cost - win_cost
    print('composite %2d done (%.0fs)' % (ci, time.time() - t0), flush=True)
np.savez_compressed(os.path.join(t2lib.OUT, 'raw', 'q3_sim%s.npz' % TAG), res_b=res_b, imp_b=imp_b, cost_b=cost_b, res_c=res_c, cost_c=cost_c, imp_c=imp_c, nopen_c=nopen_c,
                    Y12=Y12, Ybase=Ybase, costB0=costB0, Yall=Yall, dgain=dgain, dcost=dcost, dcost_loser=dcost_loser, d_meas=d_meas, d_oracle=d_oracle,
                    stage_info=np.array(stage_info), K_LIST=K_LIST, ROUNDS=ROUNDS, M_LIST=M_LIST, K0_LIST=K0_LIST, T_LIST=T_LIST, SIGQ=SIGQ, SETUP=SETUP, GAMMA=GAMMA, BETA=BETA)
print('saved')
