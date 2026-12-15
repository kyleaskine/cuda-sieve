#!/usr/bin/env python3
"""T2c confirmation analysis.  usage: analyse_conf.py SIZE
Paired (wall_default - wall_B)/wall_default over T2cf<SIZE>_00..05, wall = sum of the outer walls of all sessions; bootstrap 2000 (seed 20261209).
Also the driver's accumulated stage times, the polyselect line, whether the sign normalisation fired."""
import json, math, os, random, re, sys
import numpy as np
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'raw')
S = int(sys.argv[1])
rs = {(r['id'], r['arm']): r for r in map(json.loads, open(os.path.join(RAW, 'conf_c%d.jsonl' % S)))}
ids = sorted({k[0] for k in rs if (k[0], 'default') in rs and (k[0], 'B') in rs})
print('runs', len(rs), 'factored', sum(r['factored'] for r in rs.values()), 'factors match recorded p,q', sum(r['factors_match'] for r in rs.values()),
      'rc!=0', sum(r['rc'] != 0 for r in rs.values()), 'signfix fired in', sum(bool(r.get('signfix_used')) for r in rs.values()), 'runs; sessions per run', [r['sessions'] for r in rs.values()])


def lost_work(cid, arm):
    """Post-hoc (not pre-registered): seconds of work thrown away by session cuts, read from driver.log.  A cut inside an msieve -nc1 attempt
    loses the time since that attempt started; a cut inside linear algebra loses the time since the stage started; a cut inside sieving loses ~0
    (bench resumes its checkpoint).  Returns (lost seconds, list of phases at the cuts)."""
    txt = open(os.path.join(RAW, 'work_conf_c%d_%s_%s' % (S, cid, arm), 'driver.log'), errors='replace').read()
    lost, phases = 0.0, []
    for sess in re.split(r'\n##### session \d+ start[^\n]*\n', txt)[1:]:
        m = re.search(r'\[([0-9.]+)s\] signal 15 received', sess)
        if not m:
            continue
        tcut = float(m.group(1))
        pre = sess[:m.start()]
        ev = [(float(x.group(1)), x.group(2)) for x in re.finditer(r'\[([0-9.]+)s\] (msieve -nc1 attempt \d+ on|nc1 attempt \d+: |======== stage \([a-z,]+\) [a-z ]+: start|======== stage \([a-z,]+\) [a-z ]+: done)', pre)]
        if not ev:
            phases.append('unknown'); continue
        t, e = ev[-1]
        if e.startswith('msieve -nc1 attempt'):
            lost += tcut - t; phases.append('nc1 attempt (lost %.0f s)' % (tcut - t))
        elif 'linear algebra: start' in e:
            lost += tcut - t; phases.append('LA (lost %.0f s)' % (tcut - t))
        else:
            phases.append('sieve/other')
    return lost, phases


rows = []
print('%-11s %8s %8s %8s | %7s %7s | %8s %8s | order' % ('id', 'wall_def', 'wall_B', 'saving', 'ps_def', 'ps_B', 'E_def', 'E_B'))
for cid in ids:
    d, b = rs[(cid, 'default')], rs[(cid, 'B')]
    s = (d['wall_sum'] - b['wall_sum']) / d['wall_sum']
    arms = ['default', 'B']; random.Random('T2c-conf-order-' + cid).shuffle(arms)
    ld, pd = lost_work(cid, 'default'); lb, pb = lost_work(cid, 'B')
    rows.append((s, d['wall_sum'], b['wall_sum'], d['stages'], b['stages'], ld, lb, pd, pb))
    print('%-11s %8.1f %8.1f %+8.4f | %7.1f %7.1f | %8s %8s | %s' % (cid, d['wall_sum'], b['wall_sum'], s, d['stages'].get('polyselect', 0), b['stages'].get('polyselect', 0), d.get('poly_E'), b.get('poly_E'), '>'.join(arms)))
s = np.array([r[0] for r in rows])
rng = np.random.default_rng(20261209)
m = np.array([s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)])
lo, hi = np.percentile(m, [2.5, 97.5])
print('mean saving %+.4f  se %.4f  sd %.4f  95%% boot [%+.4f, %+.4f]  composites with negative saving: %d of %d' % (s.mean(), s.std(ddof=1) / math.sqrt(len(s)), s.std(ddof=1), lo, hi, int((s < 0).sum()), len(s)))
print('mean wall default %.1f, B %.1f, diff %.1f s' % (np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows]), np.mean([r[1] - r[2] for r in rows])))
for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt'):
    a = np.mean([r[3].get(k, np.nan) for r in rows]); b = np.mean([r[4].get(k, np.nan) for r in rows])
    print('  stage %-10s default %7.1f  B %7.1f  (B - default %+.1f)' % (k, a, b, b - a))

print('\nPOST HOC (not pre-registered): wall minus work lost to session cuts (nc1 attempt / LA in flight at a cut)')
adj = np.array([(r[1] - r[5] - (r[2] - r[6])) / (r[1] - r[5]) for r in rows])
m2 = np.array([adj[rng.integers(0, len(adj), len(adj))].mean() for _ in range(2000)])
print('adjusted saving mean %+.4f se %.4f 95%% boot [%+.4f, %+.4f]; lost work default %s B %s' % (adj.mean(), adj.std(ddof=1) / math.sqrt(len(adj)), *np.percentile(m2, [2.5, 97.5]), [round(r[5]) for r in rows], [round(r[6]) for r in rows]))
for cid, r in zip(ids, rows):
    print('  %s cuts default: %s | B: %s' % (cid, r[7], r[8]))
