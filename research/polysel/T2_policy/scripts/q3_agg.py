"""Q3 aggregation: frontiers, leave-one-composite-out selection, bootstrap over composites, percent of the 284.8 s job."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t2lib

TAG = sys.argv[2] if len(sys.argv) > 2 else ''
Z = np.load(os.path.join(t2lib.OUT, 'raw', 'q3_sim%s.npz' % TAG))
S0, JOB = t2lib.SIEVE_S0, t2lib.JOB
GAM = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != '-' else float(Z['GAMMA'])
rng = np.random.default_rng(99)
K_LIST, ROUNDS, M_LIST, K0_LIST, T_LIST, SIGQ, SETUP = [list(Z[k]) for k in ('K_LIST', 'ROUNDS', 'M_LIST', 'K0_LIST', 'T_LIST', 'SIGQ', 'SETUP')]
nC, R = Z['Y12'].shape
Yb = Z['Ybase']
cB0 = Z['costB0']
print('gamma used for net job seconds: %.3f ; S0 = %.1f s ; job = %.1f s ; mean baseline cost B0 = %.2f s (stage 1+size %.2f + 12 ropt); baseline sanity: Y12 == Ybase: %s' % (
    GAM, S0, JOB, cB0.mean(), cB0.mean() - 12 * np.mean(Z['stage_info'][:, 3]), np.allclose(Z['Y12'], Yb[:, None])))
si = Z['stage_info']
print('stage-1 model per composite: files F %.1f, w_wu %.2f s, c_start %.2f s, c2 %.3f s per ropt' % tuple(si[:, :4].mean(0)))


def ms(v):
    v = np.asarray(v)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def boot(v, B=4000):
    n = len(v)
    b = np.array([v[rng.integers(0, n, n)].mean() for _ in range(B)])
    return np.percentile(b, [2.5, 97.5])


# ---- config tables: per composite means  -> arrays [config, composite]
cfg, cost, dY, net, nopen, imp = [], [], [], [], [], []
exp_term = lambda Y, c: np.mean(np.exp(-GAM * (Y - Yb[c])))
for ri, rr in enumerate(ROUNDS):
    for ki, k in enumerate(K_LIST):
        cfg.append(('b', 'rounds=%d k=%d' % (rr, k)))
        cs = Z['cost_b'][:, ri, ki]
        Y = Z['res_b'][:, :, ri, ki]
        cost.append(cs); dY.append((Y - Yb[:, None]).mean(1))
        net.append(np.array([cB0[c] + S0 - (cs[c] + S0 * exp_term(Y[c], c)) for c in range(nC)]))
        nopen.append(np.full(nC, k)); imp.append(Z['imp_b'][:, :, ri, ki].mean(1))
for v in (0, 1):
    for ri, rr in enumerate(ROUNDS):
        for mi, m in enumerate(M_LIST):
            cfg.append(('c%d' % (v + 1), 'rounds=%d m=%.2f' % (rr, m)))
            cs = Z['cost_c'][:, v, :, ri, mi]
            Y = Z['res_c'][:, v, :, ri, mi]
            cost.append(cs.mean(1)); dY.append((Y - Yb[:, None]).mean(1))
            net.append(np.array([cB0[c] + S0 - (cs[c].mean() + S0 * exp_term(Y[c], c)) for c in range(nC)]))
            nopen.append(Z['nopen_c'][:, v, :, ri, mi].mean(1)); imp.append(Z['imp_c'][:, v, :, ri, mi].mean(1))
fam = np.array([c[0] for c in cfg]); lab = [c[1] for c in cfg]
cost, dY, net, nopen, imp = map(np.array, (cost, dY, net, nopen, imp))
sav_cost = cB0[None, :] - cost          # seconds saved in search cost per composite
base_idx = lab.index('rounds=4 k=12')
print('sanity: config rounds=4 k=12 net saving %.4f s, dY %.5f' % (net[base_idx].mean(), dY[base_idx].mean()))


def report_family(name, mask, strict_eq=True):
    idx = np.flatnonzero(mask)
    # in-sample best by net saving
    best = idx[np.argmax(net[idx].mean(1))]
    m, s = ms(net[best])
    print('  in-sample best net: %-26s net saving %.2f +- %.2f s (%.2f%% of job), search cost saved %.2f s, dlnE %+.4f, mean #ropt %.1f, imputed share %.3f'
          % (lab[best], m, s, 100 * m / JOB, sav_cost[best].mean(), dY[best].mean(), nopen[best].mean(), imp[best].mean()))
    # LOCO selection by net
    held = np.zeros(nC); held_dY = np.zeros(nC); held_cost = np.zeros(nC)
    chosen = []
    for c in range(nC):
        tr = [j for j in range(nC) if j != c]
        b = idx[np.argmax(net[idx][:, tr].mean(1))]
        held[c], held_dY[c], held_cost[c] = net[b, c], dY[b, c], sav_cost[b, c]
        chosen.append(lab[b])
    m, s = ms(held); lo, hi = boot(held)
    print('  LOCO (net criterion): held-out net saving %.2f +- %.2f s = %.2f%% of job [95%% CI %.2f%%, %.2f%%], held-out dlnE %+.4f, cost saved %.2f s ; most chosen: %s' %
          (m, s, 100 * m / JOB, 100 * lo / JOB, 100 * hi / JOB, held_dY.mean(), held_cost.mean(), max(set(chosen), key=chosen.count)))
    # strict equal E: mean dY (training) >= 0, then min cost
    if strict_eq and (dY[idx].mean(1) >= 0.0).sum() == 0:
        print('  strict equal E: INFEASIBLE (no configuration of this family reaches the baseline mean E)')
    elif strict_eq:
        held = np.zeros(nC); held_dY = np.zeros(nC); chosen = []; held_net = np.zeros(nC)
        for c in range(nC):
            tr = [j for j in range(nC) if j != c]
            ok = idx[dY[idx][:, tr].mean(1) >= 0.0]
            b = ok[np.argmax(sav_cost[ok][:, tr].mean(1))]
            held[c], held_dY[c], held_net[c] = sav_cost[b, c], dY[b, c], net[b, c]
            chosen.append(lab[b])
        m, s = ms(held); lo, hi = boot(held)
        m2, s2 = ms(held_net)
        print('  LOCO (strict equal E: mean dlnE >= 0 on the 23, then min cost): held-out cost saving %.2f +- %.2f s = %.2f%% of job [95%% CI %.2f%%, %.2f%%]; held-out dlnE %+.4f ; net-with-E %.2f s (%.2f%%); chosen %s'
              % (m, s, 100 * m / JOB, 100 * lo / JOB, 100 * hi / JOB, held_dY.mean(), m2, 100 * m2 / JOB, max(set(chosen), key=chosen.count)))
        ok = idx[dY[idx].mean(1) >= 0.0]
        b = ok[np.argmax(sav_cost[ok].mean(1))]
        print('  in-sample strict equal-E cheapest: %-26s cost saved %.2f s (%.2f%%), dlnE %+.4f' % (lab[b], sav_cost[b].mean(), 100 * sav_cost[b].mean() / JOB, dY[b].mean()))


print()
print('================ (b) fixed cascade ================')
for rr in (4, 1, 2, 3):
    print(' -- restricted to rounds=%d (f = %s of the work-unit files)' % (rr, '%d/%d' % (min(4 * rr, 15), 15)))
    mask = (fam == 'b') & np.array([l.startswith('rounds=%d ' % rr) for l in lab])
    report_family('b%d' % rr, mask)
print(' -- all rounds (the f<1 direction is the SECONDARY question)')
report_family('b', fam == 'b')
print('================ (c) online Weitzman sorted-stop ================')
for v in ('c1', 'c2'):
    for rr in (4, 3, 2):
        print(' -- %s rounds=%d' % (v, rr))
        report_family(v, (fam == v) & np.array([l.startswith('rounds=%d ' % rr) for l in lab]))
    print(' -- %s, all rounds' % v)
    report_family(v, fam == v)

print()
print('---- table (b) at f=1 (rounds=4): k, cost saved vs B0, dlnE, net, P(imputed) ----')
for k in K_LIST:
    i = lab.index('rounds=4 k=%d' % k)
    m, s = ms(net[i])
    print('  k=%2d: search cost %.1f s (saves %+.2f), dlnE %+.4f, net saving %+.2f +- %.2f s = %+.2f%% job, imputed %.3f' % (k, cost[i].mean(), sav_cost[i].mean(), dY[i].mean(), m, s, 100 * m / JOB, imp[i].mean()))
print('---- table (b) at k=12, vs search effort (rounds of 4 work units) ----')
for rr in ROUNDS:
    i = lab.index('rounds=%d k=12' % rr)
    m, s = ms(net[i])
    print('  rounds=%d: search cost %.1f s (saves %+.2f), dlnE %+.4f, net saving %+.2f +- %.2f s = %+.2f%% job, imputed %.3f, composites with net<0: %d' % (rr, cost[i].mean(), sav_cost[i].mean(), dY[i].mean(), m, s, 100 * m / JOB, imp[i].mean(), (net[i] < 0).sum()))

print()
print('---- expected best E at equal total search cost (in-sample best config per family under each budget; dlnE vs B0 mean +- se) ----')
for B in (5, 10, 15, 20, 25, 34):
    line = 'budget<=%2d s: ' % B
    for f in ('b', 'c1', 'c2'):
        idx = np.flatnonzero((fam == f) & (cost.mean(1) <= B))
        if len(idx) == 0:
            line += '%s: n/a ; ' % f
            continue
        b = idx[np.argmax(dY[idx].mean(1))]
        m, s = ms(dY[b])
        line += '%s: %+.4f+-%.4f (%s, cost %.1f) ; ' % (f, m, s, lab[b], cost[b].mean())
    print(' ', line)
print('  (a) all-ropt at f=1: best lnE of the completed pool - B0 = %+.4f (imputed almost entirely), cost = stage-1 %.1f + %d x %.2f s = %.0f s' % (
    (Z['Yall'].mean(1) - Yb).mean(), 24.7, 3630, si[:, 3].mean(), 24.7 + 3630 * si[:, 3].mean()))

print()
print('---- (c) at its own frontier: mean cost and dlnE per m (rounds=4), and the cost at which each reaches the baseline E (linear interpolation) ----')
for v in ('c1', 'c2'):
    pts = []
    for mi, m in enumerate(M_LIST):
        i = lab.index('rounds=4 m=%.2f' % m) if False else [j for j in range(len(lab)) if fam[j] == v and lab[j] == 'rounds=4 m=%.2f' % m][0]
        pts.append((m, cost[i].mean(), dY[i].mean(), nopen[i].mean(), net[i].mean()))
    print(' %s: ' % v + ' | '.join('m=%g: cost %.1f dlnE %+.4f ropt %.1f' % (a, b, c, d_, ) for a, b, c, d_, e in pts))
    cs = np.array([p_[1] for p_ in pts]); ds = np.array([p_[2] for p_ in pts])
    ok = np.flatnonzero(ds >= 0)
    if len(ok):
        j = ok[0]
        if j > 0:
            c_eq = cs[j - 1] + (0 - ds[j - 1]) * (cs[j] - cs[j - 1]) / (ds[j] - ds[j - 1])
        else:
            c_eq = cs[0]
        print('   %s reaches dlnE=0 at cost %.1f s (B0 costs %.1f s): saving at equal E = %.2f s = %.2f%% of job' % (v, c_eq, cB0.mean(), cB0.mean() - c_eq, 100 * (cB0.mean() - c_eq) / JOB))
    else:
        print('   %s never reaches dlnE=0 on this grid (max %+.4f)' % (v, ds.max()))
    # equal cost comparison at B0's cost
    j = int(np.argmin(np.abs(cs - cB0.mean())))
    print('   at cost %.1f (m=%g): dlnE %+.4f vs B0 0 at the same cost' % (cs[j], pts[j][0], ds[j]))

print()
print('================ (d) successive halving on the k0 best-E of the driver 12 (arms with measured yield share in brackets) ================')
for si_, su in enumerate(SETUP):
    for qi, sq in enumerate(SIGQ):
        print(' -- sigma_q=%.1f setup=%.0f s per arm' % (sq, su))
        for k0i, k0 in enumerate(K0_LIST):
            row = []
            for ti, T in enumerate(T_LIST):
                g = Z['dgain'][:, :, k0i, ti, qi, si_].mean(1)
                cfull = Z['dcost'][:, :, k0i, ti, qi, si_].mean(1)
                cl = Z['dcost_loser'][:, :, k0i, ti, qi, si_].mean(1)
                nf, nl = g - cfull, g - cl
                row.append('T=%g: gross %.2f net %.2f (%.2f%%) netL %.2f' % (T, g.mean(), nf.mean(), 100 * nf.mean() / JOB, nl.mean()))
            print('   k0=%2d [meas %.2f, oracle gross %.2f s]: ' % (k0, Z['d_meas'][:, :, k0i].mean(), Z['d_oracle'][:, :, k0i].mean()) + ' | '.join(row))
# best (d) cell, LOCO bootstrap
best = None
for k0i in range(len(K0_LIST)):
    for ti in range(len(T_LIST)):
        for qi in range(len(SIGQ)):
            for si_ in range(len(SETUP)):
                nf = (Z['dgain'][:, :, k0i, ti, qi, si_] - Z['dcost'][:, :, k0i, ti, qi, si_]).mean(1)
                nl = (Z['dgain'][:, :, k0i, ti, qi, si_] - Z['dcost_loser'][:, :, k0i, ti, qi, si_]).mean(1)
                for nm, v in (('full', nf), ('losers-only', nl)):
                    if best is None or v.mean() > best[0]:
                        best = (v.mean(), v, nm, K0_LIST[k0i], T_LIST[ti], SIGQ[qi], SETUP[si_])
v = best[1]
print('best (d) cell over ALL noise/setup assumptions (optimistic): %s accounting k0=%d T=%g s sigma_q=%.1f setup=%.0f: net %.2f +- %.2f s = %.2f%% of job, CI %s%%' %
      (best[2], best[3], best[4], best[5], best[6], v.mean(), v.std(ddof=1) / np.sqrt(nC), 100 * v.mean() / JOB, np.round(100 * boot(v) / JOB, 2)))
