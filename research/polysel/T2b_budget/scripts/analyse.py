#!/usr/bin/env python3
"""T2b analysis, exactly the pre-registered formulas (notes.md).  usage: analyse.py [runs.jsonl]  -> prints tables; also writes raw/analysis.json."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
OTHER, SIEVE = 141.4, 109.2
runs = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAW, 'runs.jsonl')):
    r = json.loads(l)
    runs[(r['id'], r['arm'])] = r
ok = {k: r for k, r in runs.items() if not r.get('failed')}
fails = [k for k, r in runs.items() if r.get('failed')]
ids = sorted({k[0] for k in runs})
cmean = np.mean([r['yield']['wall_bench'] for r in ok.values()])


def spu(r, uonly=False):
    y = r['yield']
    return (cmean if uonly else y['wall_bench']) / y['unique']


def job(r, base, uonly=False):
    return r['wall_polyselect'] + OTHER + SIEVE * spu(r, uonly) / spu(base, uonly)


def boot(x, B=2000, seed=20261209):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return np.percentile(m, [2.5, 97.5])


def saving(arm, uonly=False, subset=None):
    s = []
    for cid in (subset or ids):
        if (cid, arm) in ok and (cid, 'A34') in ok:
            b = ok[(cid, 'A34')]
            s.append((job(b, b, uonly) - job(ok[(cid, arm)], b, uonly)) / job(b, b, uonly))
    return np.array(s)


def verdict(m, lo):
    return 'POSITIVE' if (m >= 0.02 and lo > 0.01) else ('below 1%' if m < 0.01 else 'UNDECIDED')


out = {'n_failed': fails, 'cmean_wall_bench': cmean}
print('failed runs:', fails, ' composites with data:', len(ids), ' mean wall_bench %.2f' % cmean)
for label, uonly, subset in (('PRIMARY (spu = wall_bench/unique), all composites', False, None),
                             ('secondary spu_u (fixed work), all composites', True, None),
                             ('secondary: first 12 composites, primary spu', False, ids[:12])):
    print('\n' + label)
    print('%-5s %3s %8s %7s %7s  %-17s %5s %-9s  n_up n_dn  sd' % ('arm', 'n', 'mean', 'se', 'sd', '95% boot', 'neg', 'verdict'))
    for arm in ('A6', 'A12', 'A20', 'A34', 'R34'):
        if arm == 'A34':
            continue
        s = saving(arm, uonly, subset)
        if len(s) < 2:
            continue
        m, sd = s.mean(), s.std(ddof=1)
        lo, hi = boot(s)
        v = verdict(m, lo) if arm != 'R34' else 'noise'
        nup = (1.96 * sd / (m - 0.01)) ** 2 if m > 0.01 else float('inf')
        ndn = (1.96 * sd / (0.02 - m)) ** 2 if m < 0.02 else float('inf')
        print('%-5s %3d %+8.4f %7.4f %7.4f  [%+.4f,%+.4f] %5d %-9s %5.0f %5.0f' % (arm, len(s), m, sd / math.sqrt(len(s)), sd, lo, hi, int((s < 0).sum()), v, nup, ndn))
        if label.startswith('PRIMARY'):
            out[arm] = {'n': len(s), 'mean': m, 'sd': sd, 'lo': lo, 'hi': hi, 'neg': int((s < 0).sum()), 'verdict': v, 'per_composite': list(map(float, s))}

print('\nper-arm means (over composites with the arm): wall polyselect, stage1, ropt, files, k done, nrkeep, E driver, E common, spu ratio vs A34, unique ratio')
print('%-5s %3s %6s %6s %6s %6s %6s %6s %10s %8s %8s %8s' % ('arm', 'n', 'wall', 'st1', 'ropt', 'files', 'kdone', 'nrkeep', 'E', 'E/E34', 'spu/spu34', 'uniq/u34'))
for arm in ('A6', 'A12', 'A20', 'A34', 'R34'):
    rs = [(cid, ok[(cid, arm)]) for cid in ids if (cid, arm) in ok]
    if not rs:
        continue
    g = lambda f: np.mean([f(r) for _, r in rs])
    pairs = [(r, ok[(cid, 'A34')]) for cid, r in rs if (cid, 'A34') in ok]
    print('%-5s %3d %6.1f %6.1f %6.1f %6.1f %6.2f %6.2f %10.4g %8.4f %8.4f %8.4f' % (
        arm, len(rs), g(lambda r: r['wall_polyselect']), g(lambda r: r['wall_stage1']), g(lambda r: r['wall_ropt']), g(lambda r: r['n_stage1_files']),
        g(lambda r: r.get('n_ropt_done') or 0), g(lambda r: r['nrkeep']), g(lambda r: r['E']),
        np.mean([r['E'] / b['E'] for r, b in pairs]), np.mean([spu(r) / spu(b) for r, b in pairs]),
        np.mean([r['yield']['unique'] / b['yield']['unique'] for r, b in pairs])))
print('\nsd of wall_polyselect per arm:', {arm: round(float(np.std([ok[(c, arm)]['wall_polyselect'] for c in ids if (c, arm) in ok], ddof=1)), 2) for arm in ('A6', 'A12', 'A20', 'A34', 'R34') if sum((c, arm) in ok for c in ids) > 1})
# stage models
print('\nstage-1 model wall = 2.9 + 5.45*ceil(F/4): residual (observed - model) per arm; ropt laws R1=0.724k, R2=7.4+0.139k: residual per arm and RMS')
allr = list(ok.values())
for arm in ('A6', 'A12', 'A20', 'A34', 'R34'):
    rs = [r for r in allr if r['arm'] == arm]
    if not rs:
        continue
    st = [r['wall_stage1'] - (2.9 + 5.45 * math.ceil(r['n_stage1_files'] / 4)) for r in rs]
    r1 = [r['wall_ropt'] - 0.724 * (r.get('n_ropt_done') or 0) for r in rs]
    r2 = [r['wall_ropt'] - (7.4 + 0.139 * (r.get('n_ropt_done') or 0)) for r in rs]
    print('%-5s stage1 resid %+6.2f  ropt R1 resid %+6.2f  R2 resid %+6.2f  (n=%d)' % (arm, np.mean(st), np.mean(r1), np.mean(r2), len(rs)))
rm = lambda f: math.sqrt(np.mean([f(r) ** 2 for r in allr]))
print('RMS ropt residual: R1 %.2f s, R2 %.2f s;  stage-1 model RMS %.2f s' % (
    rm(lambda r: r['wall_ropt'] - 0.724 * (r.get('n_ropt_done') or 0)), rm(lambda r: r['wall_ropt'] - (7.4 + 0.139 * (r.get('n_ropt_done') or 0))),
    rm(lambda r: r['wall_stage1'] - (2.9 + 5.45 * math.ceil(r['n_stage1_files'] / 4)))))
k = np.array([r.get('n_ropt_done') or 0 for r in allr], float); y = np.array([r['wall_ropt'] for r in allr])
A = np.vstack([np.ones_like(k), k]).T
co = np.linalg.lstsq(A, y, rcond=None)[0]
print('OLS wall_ropt = %.2f + %.3f k (all runs; k and effort confounded across arms); RMS %.2f' % (co[0], co[1], math.sqrt(np.mean((y - A @ co) ** 2))))
json.dump(out, open(os.path.join(RAW, 'analysis.json'), 'w'), default=float)
