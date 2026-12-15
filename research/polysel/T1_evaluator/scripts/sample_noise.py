#!/usr/bin/env python3
"""Sample-sieve noise from T0's own run logs.  Each T0 yield run sieves the 100000-q band in two passes over DISJOINT
special-q sets (q classes of different (logI, J): 4140 and 3611 (q, root) pairs, band start 240000), and the bench run log
(`yield.rels.runlog`) has one 'band end' line per pass (2 or 3 passes depending on the polynomial; pass 0 = the first q class, 'rest' = the other passes pooled) with nq, raw relations and wall ms/q.  So each candidate has two
disjoint half-band samples: s_pass = nq * wall_ms_per_q / raw_rel (seconds per RAW relation, setup excluded).
Measured quantities only; the 'sample' here is half the band (about 53 / 47 percent), not the short sample a real run would use.
usage: python3 -I sample_noise.py"""
import glob, json, math, os, re, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis_c110 as an

T0RAW = os.path.join(an.T1, '..', 'T0_data', 'raw')


def passes(cid, pi):
    fn = os.path.join(T0RAW, cid, 'y', 'p%04d_r0' % pi, 'yield.rels.runlog')
    out = []
    for line in open(fn):
        m = re.search(r'band end\s+nq=(\d+)\s+rel=(\d+).*?wall=([0-9.]+)ms/q', line)
        if m:
            nq, rel, w = int(m.group(1)), int(m.group(2)), float(m.group(3))
            out.append(dict(nq=nq, rel=rel, sec=nq * w / 1000.0))
    return out


def main():
    comps = an.load(False)
    an.add_p8(comps)
    ids = sorted(comps)
    D = {}
    for c in ids:
        M = [x for x in comps[c] if x['spu']]
        for x in M:
            ps = passes(c, x['pool_index'])
            assert len(ps) in (1, 2, 3), (c, x['pool_index'], len(ps))
            x['npass'] = len(ps)
            x['s0'] = ps[0]['sec'] / ps[0]['rel']
            x['s1'] = sum(q['sec'] for q in ps[1:]) / sum(q['rel'] for q in ps[1:]) if len(ps) > 1 else x['s0']   # 1 pass (7 of 480 runs): the sample IS the whole band
            x['sec_sum'] = sum(q['sec'] for q in ps)
            x['share0'] = ps[0]['nq'] / sum(q['nq'] for q in ps)
        D[c] = M
    print('passes parsed for', sum(len(v) for v in D.values()), 'runs')
    # noise: within-composite sd of log(s_pass / spu) after removing the composite mean; and half-vs-half
    r0, r1, r01 = [], [], []
    t0, t1, t01 = [], [], []
    for c in ids:
        M = D[c]
        ls = np.log([x['spu'] for x in M]); l0 = np.log([x['s0'] for x in M]); l1 = np.log([x['s1'] for x in M])
        r0.append(np.std((l0 - ls), ddof=1)); r1.append(np.std((l1 - ls), ddof=1)); r01.append(np.std(l0 - l1, ddof=1))
        t0.append(stats.kendalltau(l0, ls)[0]); t1.append(stats.kendalltau(l1, ls)[0]); t01.append(stats.kendalltau(l0, l1)[0])
    f = lambda v: '%.2f%% (SE %.2f)' % (100 * np.mean(v), 100 * np.std(v, ddof=1) / math.sqrt(len(v)))
    print('sd over candidates of log(s_pass0 / spu_full), mean over composites: %s' % f(r0))
    print('sd of log(s_rest / spu_full): %s' % f(r1))
    print('sd of log(s_pass0 / s_rest): %s' % f(r01))
    g = lambda v: '%.3f (SE %.3f)' % (np.mean(v), np.std(v, ddof=1) / math.sqrt(len(v)))
    print('Kendall tau pass0 sample vs full spu over the 20 measured: %s; rest vs full: %s; pass0 vs rest: %s' % (g(t0), g(t1), g(t01)))
    sdfull = [np.std(np.log([x['spu'] for x in D[c]]), ddof=1) for c in ids]
    print('for scale: sd of log spu over the 20 measured candidates, mean over composites: %s' % f(sdfull))
    top15 = [np.std(np.log([x['spu'] for x in D[c] if x['E_rank'] <= 15]), ddof=1) for c in ids]
    print('sd of log spu over the top 15 by E: %s' % f(top15))
    # sample sieving with a half-band sample: top k by predictor, pick by the sample metric, regret on the full-band spu
    print('\nsample sieving with the pass-0 / pass-1 half-band sample as the measurement (regret on full-band spu, percent, mean (SE)); zero = composites with regret 0')
    print('%-6s %-3s %-22s %-22s' % ('pred', 'k', 'sample = pass 0 (53%)', 'sample = rest'))
    for p in ('P1', 'P2', 'P4', 'P5'):
        for k in (1, 2, 3, 5, 20):
            res = []
            for sk in ('s0', 's1'):
                reg = []
                for c in ids:
                    M = D[c]
                    top = sorted(M, key=lambda x: -x[p])[:k]
                    pick = min(top, key=lambda x: x[sk])
                    reg.append(100 * (pick['spu'] / min(x['spu'] for x in M) - 1))
                res.append('%.2f (%.2f) zero %2d' % (np.mean(reg), np.std(reg, ddof=1) / math.sqrt(len(reg)), sum(r < 1e-9 for r in reg)))
            print('%-6s %-3d %-22s %-22s' % (p, k, res[0], res[1]))
    # fraction of wall: the passes' sieve seconds vs wall_bench
    ratio = [x['sec_sum'] / (x['spu'] * x['uni']) for c in ids for x in D[c]]
    print('\nsum of the two pass sieve seconds / bench driver wall: mean %.3f min %.3f max %.3f (rest = setup, factor-base build, teardown)' % (
        np.mean(ratio), min(ratio), max(ratio)))
    frac0 = [passes(c, x['pool_index'])[0]['sec'] / x['sec_sum'] for c in ids[:3] for x in D[c]]
    print('pass-0 share of the sieve seconds: mean %.3f; pass-0 share of the (q,root) pairs: mean %.3f min %.3f max %.3f; passes: %s' % (np.mean(frac0), np.mean([x['share0'] for c in ids for x in D[c]]), min(x['share0'] for c in ids for x in D[c]), max(x['share0'] for c in ids for x in D[c]), {n: sum(x['npass']==n for c in ids for x in D[c]) for n in (1, 2, 3)}))


main()
