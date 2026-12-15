#!/usr/bin/env python3
"""T2b confirmation analysis: paired (wall_default - wall_B12)/wall_default over T2bf110_00..07, bootstrap 2000 (seed 20261209), plus stage times from driver.log."""
import json, math, os, re
import numpy as np
RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'raw')
rs = {(r['id'], r['arm']): r for r in map(json.loads, open(os.path.join(RAW, 'conf.jsonl')))}
ids = sorted({k[0] for k in rs})
print('runs', len(rs), 'factored', sum(r['factored'] for r in rs.values()), 'factors match recorded p,q', sum(r['factors_match'] for r in rs.values()), 'rc!=0', sum(r['rc'] != 0 for r in rs.values()))
rows = []
print('%-11s %8s %8s %8s | %7s %7s | %8s %8s | order' % ('id', 'wall_def', 'wall_B12', 'saving', 'ps_def', 'ps_B12', 'E_def', 'E_B12'))
import random
for cid in ids:
    d, b = rs[(cid, 'default')], rs[(cid, 'B12')]
    def stages(arm):
        t = open(os.path.join(RAW, 'work_conf_%s_%s' % (cid, arm), 'driver.log'), errors='replace').read()
        blk = t[t.rfind('stage times'):]
        return {k: float(m.group(1)) for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt') for m in [re.search(r'\n\S*\s+%s\s+([0-9.]+) s' % k, blk)] if m}
    sd, sb = stages('default'), stages('B12')
    s = (d['wall_outer'] - b['wall_outer']) / d['wall_outer']
    arms = ['default', 'B12']; random.Random('T2b-conf-order-' + cid).shuffle(arms)
    rows.append((s, d['wall_outer'], b['wall_outer'], sd, sb))
    print('%-11s %8.1f %8.1f %+8.4f | %7.1f %7.1f | %8s %8s | %s' % (cid, d['wall_outer'], b['wall_outer'], s, sd.get('polyselect', 0), sb.get('polyselect', 0), d.get('poly_E'), b.get('poly_E'), '>'.join(arms)))
s = np.array([r[0] for r in rows])
rng = np.random.default_rng(20261209)
m = np.array([s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)])
lo, hi = np.percentile(m, [2.5, 97.5])
print('mean saving %+.4f  se %.4f  sd %.4f  95%% boot [%+.4f, %+.4f]  composites with negative saving: %d of %d' % (s.mean(), s.std(ddof=1) / math.sqrt(len(s)), s.std(ddof=1), lo, hi, int((s < 0).sum()), len(s)))
print('mean wall default %.1f, B12 %.1f, diff %.1f s' % (np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows]), np.mean([r[1] - r[2] for r in rows])))
for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt'):
    a = np.mean([r[3].get(k, np.nan) for r in rows]); b = np.mean([r[4].get(k, np.nan) for r in rows])
    print('  stage %-10s default %7.1f  B12 %7.1f  (B12 - default %+.1f)' % (k, a, b, b - a))
