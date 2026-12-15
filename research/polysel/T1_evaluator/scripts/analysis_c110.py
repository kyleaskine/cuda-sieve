#!/usr/bin/env python3
"""Step 2 of 'analysis c110' (pre-registered in notes.md A0).  CPU-light.  python3 -I analysis_c110.py [--union] [--json OUT]
Reads T0_data/raw/c110.jsonl, raw/c110_scores/*.jsonl (score_c110.py) and, with --union, raw/c110_extra_yield.jsonl.
The measured set of a composite = the candidates with a yield (table, plus the extra runs with --union)."""
import argparse, glob, json, math, os, random, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
T1 = os.path.dirname(HERE)
SIZE = int(os.environ.get('T1_SIZE', '110'))
TABLE = os.path.join(T1, '..', 'T0_data', 'raw', 'c%d.jsonl' % SIZE)
SCORES = os.path.join(T1, 'raw', 'c%d_scores' % SIZE)
EXTRA = os.path.join(T1, 'raw', 'c%d_extra_yield.jsonl' % SIZE)

PRED = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9a', 'P9b']
DECISION = ['P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']


def load(union):
    rows = {}
    for line in open(TABLE):
        r = json.loads(line)
        rows.setdefault(r['id'], []).append(r)
    sc = {}
    for fn in glob.glob(os.path.join(SCORES, '*.jsonl')):
        for line in open(fn):
            s = json.loads(line)
            sc[(s['id'], s['pool_index'])] = s
    extra = {}
    if union and os.path.exists(EXTRA):
        for line in open(EXTRA):
            e = json.loads(line)
            if e.get('kind') == 'extra' and e.get('sec_per_urel') and e.get('rc_bench') == 'rc0':
                extra[(e['id'], e['pool_index'])] = e
    comps = {}
    for cid in sorted(rows):
        L = []
        for r in rows[cid]:
            s = sc[(cid, r['pool_index'])]
            spu, uni, src = r.get('yield_sec_per_urel'), r.get('yield_unique'), 'T0' if r.get('yield_kind') else None
            if spu is None and (cid, r['pool_index']) in extra:
                e = extra[(cid, r['pool_index'])]
                spu, uni, src = e['sec_per_urel'], e['unique'], 'extra'
            x = dict(pool_index=r['pool_index'], E=r['E'], E_rank=r['E_rank'], alpha=s['alpha_mine'], size=r['size_exp_E'], spu=spu, uni=uni, src=src, kind=r.get('yield_kind'),
                     P1=r['E'], P2=s['P2'], P3=s['P3'], P4=s['P4'], P5=s['P5'], P9a=s['P9a'], P9b=s['P9b'],
                     P6=-r['size_exp_E'], P7=-s['alpha_mine'])
            L.append(x)
        comps[cid] = L
    return comps


def idx(cid):
    return int(cid.split('_')[1])


def p8_scores(comps, train_ids):
    """fit log spu = a_i + b1 log E + b2 alpha on the measured candidates of train_ids; return (b1, b2, c)."""
    X, y = [], []
    for cid in train_ids:
        M = [x for x in comps[cid] if x['spu']]
        ly = np.log([x['spu'] for x in M]); le = np.log([x['E'] for x in M]); al = np.array([x['alpha'] for x in M])
        X.append(np.c_[le - le.mean(), al - al.mean()]); y.append(ly - ly.mean())
    X, y = np.vstack(X), np.concatenate(y)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b[0], b[1], b[1] / b[0]


def add_p8(comps, split=None):
    ids = sorted(comps)
    if split is None:
        A = [c for c in ids if idx(c) % 2 == 0]
    else:
        A = split
    Bh = [c for c in ids if c not in A]
    fits = {}
    for train, test in ((A, Bh), (Bh, A)):
        b1, b2, c = p8_scores(comps, train)
        for cid in test:
            for x in comps[cid]:
                x['P8'] = -(b1 * math.log(x['E']) + b2 * x['alpha'])
        fits['train=%d comps (first %s)' % (len(train), train[0])] = (b1, b2, c)
    return fits


def regret(M, key, outcome='spu'):
    """percent worse than the best measured; M = measured candidates."""
    best = max(M, key=lambda x: x[key])
    if outcome == 'spu':
        return 100.0 * (best['spu'] / min(x['spu'] for x in M) - 1.0), best
    return 100.0 * (max(x['uni'] for x in M) / best['uni'] - 1.0), best


def tau(M, key, n=None):
    if n:
        M = sorted(M, key=lambda x: x['E_rank'])[:n]
    return stats.kendalltau([x[key] for x in M], [-x['spu'] for x in M])[0]


def mse(v):
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v))


def analyse(comps, label):
    out = {'label': label}
    ids = sorted(comps)
    meas = {c: [x for x in comps[c] if x['spu']] for c in ids}
    out['n_measured'] = {c: len(meas[c]) for c in ids}
    R, RU, T, T15, PICK = {}, {}, {}, {}, {}
    for p in PRED:
        R[p] = np.array([regret(meas[c], p)[0] for c in ids])
        RU[p] = np.array([regret(meas[c], p, 'uni')[0] for c in ids])
        T[p] = np.array([tau(meas[c], p) for c in ids])
        T15[p] = np.array([tau(meas[c], p, 15) for c in ids])
        PICK[p] = [regret(meas[c], p)[1] for c in ids]
    lines = []
    lines.append('%-5s %-18s %-18s %-26s %-9s %-14s %-16s %-14s' % (
        'pred', 'regret spu % (SE)', 'regret uniq % (SE)', 'paired d vs P1 (SE) [t]', 'better/=/worse', 'tau 20 (SE)', 'tau top15 (SE)', 'n same pick as P1'))
    tab = {}
    for p in PRED:
        r, rs = mse(R[p]); ru, rus = mse(RU[p]); t, ts = mse(T[p]); t15, t15s = mse(T15[p])
        d = R[p] - R['P1']
        dm, ds = mse(d)
        nb, ne, nw = int((d < -1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d > 1e-9).sum())
        same = sum(PICK[p][i]['pool_index'] == PICK['P1'][i]['pool_index'] for i in range(len(ids)))
        tstat = dm / ds if ds > 0 else float('nan')
        lines.append('%-5s %5.2f (%4.2f)      %5.2f (%4.2f)      %6.2f (%4.2f) [%5.2f]        %2d/%2d/%2d    %6.3f (%5.3f)  %6.3f (%5.3f)  %d' % (
            p, r, rs, ru, rus, dm, ds, tstat, nb, ne, nw, t, ts, t15, t15s, same))
        tab[p] = dict(regret=r, regret_se=rs, regret_u=ru, regret_u_se=rus, d_mean=dm, d_se=ds, t=tstat, better=nb, equal=ne, worse=nw,
                      tau=t, tau_se=ts, tau15=t15, tau15_se=t15s, same_pick=same,
                      regrets=R[p].tolist(), regrets_u=RU[p].tolist(), tau_list=T[p].tolist(), picks=[x['pool_index'] for x in PICK[p]])
    out['table'] = tab
    out['table_text'] = '\n'.join(lines)
    # decision
    dec = {}
    for p in DECISION:
        t = tab[p]
        dec[p] = dict(gain_pts=tab['P1']['regret'] - t['regret'], z=(-t['t']),
                      better=(tab['P1']['regret'] - t['regret'] >= 2.0 and -t['t'] >= 2.0),
                      better_by_1pt=(tab['P1']['regret'] - t['regret'] >= 1.0))
    out['decision'] = dec
    if all(not d['better_by_1pt'] for d in dec.values()):
        verdict = 'no better'
    elif any(d['better'] for d in dec.values()):
        verdict = 'better than E: ' + ','.join(p for p, d in dec.items() if d['better'])
    else:
        verdict = 'inconclusive'
    out['verdict'] = verdict
    # spread, noise floor, oracle
    spread15 = []
    for c in ids:
        top = [x for x in meas[c] if x['E_rank'] <= 15]
        s = [x['spu'] for x in top]
        spread15.append(100 * (max(s) / min(s) - 1))
    allsp = [100 * (max(x['spu'] for x in meas[c]) / min(x['spu'] for x in meas[c]) - 1) for c in ids]
    out['spread_top15_pct'] = mse(spread15) + (min(spread15), max(spread15))
    out['spread_all_pct'] = mse(allsp) + (min(allsp), max(allsp))
    sd_log = [np.std(np.log([x['spu'] for x in meas[c] if x['E_rank'] <= 15]), ddof=1) * 100 for c in ids]
    out['sd_logspu_top15_pct'] = mse(sd_log)
    out['oracle_regret_P1'] = (tab['P1']['regret'], tab['P1']['regret_se'])
    # regret of P1 within top-15 only (best of the E-top15 set)
    r15 = []
    for c in ids:
        top = [x for x in meas[c] if x['E_rank'] <= 15]
        r15.append(100 * (min(x['spu'] for x in top) / min(x['spu'] for x in meas[c]) - 1) * -1)
    # = how much better is the best of the top 15 than ... (0 if the best of 20 is in top 15)
    out['best20_is_in_top15'] = sum(min(meas[c], key=lambda x: x['spu'])['E_rank'] <= 15 for c in ids)
    # coverage: global best of each predictor among all 80 vs measured set
    cov = {}
    for p in ['P1', 'P2', 'P3', 'P4', 'P5', 'P9a', 'P9b', 'P6', 'P7']:
        outside, ranks, first_in = 0, [], []
        for c in ids:
            g = max(comps[c], key=lambda x: x[p])
            outside += g['spu'] is None
            ranks.append(g['E_rank'])
            # how many of the predictor's top 5 are outside the measured set
            top5 = sorted(comps[c], key=lambda x: -x[p])[:5]
            first_in.append(sum(x['spu'] is None for x in top5))
        cov[p] = dict(global_best_outside=outside, mean_E_rank_of_global_best=float(np.mean(ranks)), max_E_rank=int(max(ranks)),
                      top5_outside_mean=float(np.mean(first_in)), top5_outside_total=int(sum(first_in)))
    out['coverage'] = cov
    # sample sieving
    best = min(DECISION, key=lambda p: tab[p]['regret'])
    out['best_predictor'] = best
    ss = {}
    for p in sorted({'P1', best}):
        for k in (1, 2, 3, 5, 10):
            reg = []
            for c in ids:
                top = sorted(meas[c], key=lambda x: -x[p])[:k]
                pick = min(top, key=lambda x: x['spu'])
                reg.append(100 * (pick['spu'] / min(x['spu'] for x in meas[c]) - 1))
            ss[(p, k)] = mse(reg) + (int(sum(r < 1e-9 for r in reg)),)
    out['sample_sieve'] = {'%s_k%d' % pk: v for pk, v in ss.items()}
    return out


def pr(o):
    print('=== %s ===' % o['label'])
    print('measured per composite: min %d max %d' % (min(o['n_measured'].values()), max(o['n_measured'].values())))
    print(o['table_text'])
    print('decision (gain in regret points vs P1, z = -t):')
    for p, d in o['decision'].items():
        print('  %s gain %+.2f pts, z %+.2f, better(>=2pts & >=2SE) %s, >=1pt %s' % (p, d['gain_pts'], d['z'], d['better'], d['better_by_1pt']))
    print('VERDICT:', o['verdict'])
    print('spread max/min-1 of spu, top 15 by E (%%): mean %.2f SE %.2f min %.2f max %.2f' % o['spread_top15_pct'])
    print('spread over all measured (%%): mean %.2f SE %.2f min %.2f max %.2f' % o['spread_all_pct'])
    print('sd of log spu among top 15 by E (%%): mean %.2f SE %.2f' % o['sd_logspu_top15_pct'])
    print('oracle regret of P1 (= mean percent a perfect predictor would gain over P1 among the measured): %.2f (SE %.2f)' % o['oracle_regret_P1'])
    print('composites whose measured best is among the top 15 by E: %d / %d' % (o['best20_is_in_top15'], len(o['n_measured'])))
    print('coverage (global best over all 80 root-optimised candidates, outside measured set):')
    for p, c in o['coverage'].items():
        print('  %-4s outside %2d / 24, mean E-rank of its global best %.1f (max %d); top-5 outside measured: %d of 120 (%.2f per composite)' % (
            p, c['global_best_outside'], c['mean_E_rank_of_global_best'], c['max_E_rank'], c['top5_outside_total'], c['top5_outside_mean']))
    print('sample sieving (best predictor = %s): regret mean (SE), n composites with regret 0' % o['best_predictor'])
    for k, v in o['sample_sieve'].items():
        print('  %-8s %.2f (%.2f)  zero-regret %d' % (k, v[0], v[1], v[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--union', action='store_true')
    ap.add_argument('--json')
    ap.add_argument('--splits', type=int, default=0, help='extra random 12/12 splits for the P8 robustness (exploratory)')
    a = ap.parse_args()
    comps = load(a.union)
    fits = add_p8(comps)
    print('P8 fits (b1 on log E, b2 on alpha, c = b2/b1):')
    for k, v in fits.items():
        print('  ', k, 'b1 %.4f b2 %.4f c %.4f' % v)
    allfit = p8_scores(comps, sorted(comps))
    print('   in-sample all 24: b1 %.4f b2 %.4f c %.4f' % allfit)
    o = analyse(comps, 'union' if a.union else 'T0 table only')
    o['p8_fits'] = {k: list(v) for k, v in fits.items()}
    o['p8_insample'] = list(allfit)
    pr(o)
    if a.splits:
        rng = random.Random('T1-p8-splits')
        ids = sorted(comps)
        res = []
        for _ in range(a.splits):
            A = sorted(rng.sample(ids, 12))
            add_p8(comps, A)
            r = analyse(comps, 'split')['table']['P8']['regret']
            res.append(r)
        print('P8 mean regret over %d random 12/12 splits (exploratory): mean %.2f sd %.2f min %.2f max %.2f' % (
            a.splits, np.mean(res), np.std(res, ddof=1), min(res), max(res)))
        o['p8_random_splits'] = res
    if a.json:
        json.dump(o, open(a.json, 'w'), default=float)


if __name__ == '__main__':
    main()
