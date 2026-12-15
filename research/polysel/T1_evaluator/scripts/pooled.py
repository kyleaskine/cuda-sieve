#!/usr/bin/env python3
"""Pooled paired differences vs P1 from raw/analysis_c<size>.json (written by analysis_c110.py --json under T1_SIZE=<size>).
usage: python3 -I pooled.py   (prints pooled c100+c110 [the earlier report], pooled c100+c110+c120, and c120 alone)"""
import json, math, os
import numpy as np
T1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
se = lambda v: np.std(v, ddof=1) / math.sqrt(len(v))


def report(sizes):
    J = [json.load(open(os.path.join(T1, 'raw', 'analysis_c%d.json' % s))) for s in sizes]
    n = sum(len(j['table']['P1']['regrets']) for j in J)
    print('\n##### sizes %s, %d composites' % (sizes, n))
    print('%-5s %-17s %-17s %-27s %-10s %-27s %-10s %-15s' % ('pred', 'regret spu (SE)', 'regret uniq (SE)', 'paired d spu pts (SE) [t]', 'b/=/w', 'paired d uniq pts (SE) [t]', 'b/=/w', 'tau (SE)'))
    res = {}
    for p in ['P1', 'P2', 'P3', 'P4', 'P5', 'P8', 'P9a', 'P9b', 'P6', 'P7']:
        cat = lambda k, q: np.concatenate([j['table'][q][k] for j in J])
        R, R1, U, U1, T = cat('regrets', p), cat('regrets', 'P1'), cat('regrets_u', p), cat('regrets_u', 'P1'), cat('tau_list', p)
        d, du = R - R1, U - U1
        tt = lambda v: v.mean() / se(v) if se(v) > 0 else float('nan')
        res[p] = dict(gain=-d.mean(), z=-tt(d), gain_u=-du.mean(), z_u=-tt(du))
        print('%-5s %5.2f (%4.2f)     %5.2f (%4.2f)     %+6.2f (%4.2f) [%+5.2f]      %2d/%2d/%2d   %+6.2f (%4.2f) [%+5.2f]      %2d/%2d/%2d   %5.3f (%5.3f)' % (
            p, R.mean(), se(R), U.mean(), se(U), d.mean(), se(d), tt(d), (d < -1e-9).sum(), (abs(d) <= 1e-9).sum(), (d > 1e-9).sum(),
            du.mean(), se(du), tt(du), (du < -1e-9).sum(), (abs(du) <= 1e-9).sum(), (du > 1e-9).sum(), T.mean(), se(T)))
    if len(sizes) > 1:
        print('per size paired d vs P1, spu | unique, mean (SE):')
        for p in ['P2', 'P3', 'P4', 'P5', 'P8']:
            out = []
            for s, j in zip(sizes, J):
                d = np.array(j['table'][p]['regrets']) - j['table']['P1']['regrets']
                du = np.array(j['table'][p]['regrets_u']) - j['table']['P1']['regrets_u']
                out.append('c%d %+.2f (%.2f) | %+.2f (%.2f)' % (s, d.mean(), se(d), du.mean(), se(du)))
            print('  %-4s' % p, '   '.join(out))
    print('decision (gain = P1 regret - P regret, z = gain/SE; better = gain >= 2 and z >= 2; no better = no P2-P8 gain >= 1):')
    for key, lab in (('', 'sec/urel'), ('_u', 'unique')):
        for p in ['P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']:
            g, z = res[p]['gain' + key], res[p]['z' + key]
            print('  %-8s %-3s gain %+.2f pts z %+.2f better %s >=1pt %s' % (lab, p, g, z, g >= 2 and z >= 2, g >= 1))
        print('  -> %s: %s' % (lab, 'better: ' + ','.join(p for p in ['P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8'] if res[p]['gain' + key] >= 2 and res[p]['z' + key] >= 2)
              if any(res[p]['gain' + key] >= 2 and res[p]['z' + key] >= 2 for p in ['P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']) else
              ('no better' if all(res[p]['gain' + key] < 1 for p in ['P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']) else 'inconclusive')))


for sizes in ([100, 110], [100, 110, 120], [120]):
    report(sizes)
