#!/usr/bin/env python3
"""T2c analysis, the pre-registered formulas (notes.md).  usage: analyse.py SIZE   -> tables on stdout; also raw/analysis_c<SIZE>.json.
job = W + R + S * spu(arm)/spu(D);  c100: R 62.508 S 41.496;  c120: R 317.567 S 289.391.  Baseline arm D, noise arm RD."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
SIZE = int(sys.argv[1])
MODEL = {100: (62.508, 41.496), 120: (317.567, 289.391)}
OTHER, SIEVE = MODEL[SIZE]
ARMS = {100: ['XS', 'S', 'M', 'D', 'RD'], 120: ['S', 'M', 'D', 'RD']}[SIZE]
runs = {}
for l in open(os.path.join(RAW, 'runs_c%d.jsonl' % SIZE)):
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
        if (cid, arm) in ok and (cid, 'D') in ok:
            b = ok[(cid, 'D')]
            s.append((job(b, b, uonly) - job(ok[(cid, arm)], b, uonly)) / job(b, b, uonly))
    return np.array(s)


def verdict(m, lo):
    return 'POSITIVE' if (m >= 0.02 and lo > 0.01) else ('below 1%' if m < 0.01 else 'UNDECIDED')


out = {'size': SIZE, 'n_failed': fails, 'cmean_wall_bench': cmean}
print('c%d: failed runs: %s; composites with data: %d; mean wall_bench %.2f s; R=%.3f S=%.3f' % (SIZE, fails, len(ids), cmean, OTHER, SIEVE))
for label, uonly, subset in (('PRIMARY (spu = wall_bench/unique), all composites', False, None),
                             ('secondary spu_u (fixed work), all composites', True, None),
                             ('secondary: first 12 composites, primary spu', False, ids[:12])):
    print('\n' + label)
    print('%-5s %3s %8s %7s %7s  %-17s %5s %-9s  n_up n_dn' % ('arm', 'n', 'mean', 'se', 'sd', '95% boot', 'neg', 'verdict'))
    for arm in ARMS:
        if arm == 'D':
            continue
        s = saving(arm, uonly, subset)
        if len(s) < 2:
            continue
        m, sd = s.mean(), s.std(ddof=1)
        lo, hi = boot(s)
        v = verdict(m, lo) if arm != 'RD' else 'noise'
        nup = (1.96 * sd / (m - 0.01)) ** 2 if m > 0.01 else float('inf')
        ndn = (1.96 * sd / (0.02 - m)) ** 2 if m < 0.02 else float('inf')
        print('%-5s %3d %+8.4f %7.4f %7.4f  [%+.4f,%+.4f] %5d %-9s %5.0f %5.0f' % (arm, len(s), m, sd / math.sqrt(len(s)), sd, lo, hi, int((s < 0).sum()), v, nup, ndn))
        if label.startswith('PRIMARY'):
            out[arm] = {'n': len(s), 'mean': m, 'sd': sd, 'lo': lo, 'hi': hi, 'neg': int((s < 0).sum()), 'verdict': v}
cands = [(out[a]['mean'], a) for a in ARMS if a in out and a not in ('D', 'RD')]
pos = [(m, a) for m, a in cands if out[a]['verdict'] == 'POSITIVE']
print('\nSIZE VERDICT: %s' % ('KILL (no arm >= 1%%)' if all(m < 0.01 for m, _ in cands) else ('winner %s (largest mean among POSITIVE)' % max(pos)[1] if pos else 'UNDECIDED')))
out['winner'] = max(pos)[1] if pos else None
out['kill'] = all(m < 0.01 for m, _ in cands)

print('\nper-arm means: n, requested B, realised wall, wall-B, stage1, ropt, files, nrkeep, k done, #killed, #tail skipped, #retry, E driver, E common, E/E_D, spu/spu_D, uniq/uniq_D')
print('%-5s %3s %6s %6s %6s %6s %6s %6s %6s %6s %5s %5s %5s %10s %8s %8s %8s' % ('arm', 'n', 'B', 'wall', 'wall-B', 'st1', 'ropt', 'files', 'nrkeep', 'kdone', 'kill', 'skip', 'retry', 'E', 'E/E_D', 'spu/D', 'uniq/D'))
for arm in ARMS:
    rs = [(cid, ok[(cid, arm)]) for cid in ids if (cid, arm) in ok]
    if not rs:
        continue
    g = lambda f: np.mean([f(r) for _, r in rs])
    pairs = [(r, ok[(cid, 'D')]) for cid, r in rs if (cid, 'D') in ok]
    print('%-5s %3d %6.2f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.2f %5d %5d %5d %10.4g %8.4f %8.4f %8.4f' % (
        arm, len(rs), rs[0][1]['budget_arm'], g(lambda r: r['wall_polyselect']), g(lambda r: r['wall_polyselect'] - r['budget_arm']), g(lambda r: r['wall_stage1']), g(lambda r: r['wall_ropt']), g(lambda r: r['n_stage1_files']),
        g(lambda r: r['nrkeep']), g(lambda r: r.get('n_ropt_done') or 0), sum(bool(r.get('ropt_killed')) for _, r in rs), sum(bool(r.get('ropt_tail_skipped')) for _, r in rs),
        sum(bool(r.get('retry_half_budget')) for _, r in rs), g(lambda r: r['E']),
        np.mean([r['E'] / b['E'] for r, b in pairs]), np.mean([spu(r) / spu(b) for r, b in pairs]), np.mean([r['yield']['unique'] / b['yield']['unique'] for r, b in pairs])))
print('\nsd of wall_polyselect per arm:', {arm: round(float(np.std([ok[(c, arm)]['wall_polyselect'] for c in ids if (c, arm) in ok], ddof=1)), 2) for arm in ARMS if sum((c, arm) in ok for c in ids) > 1})
print('wall_polyselect max per arm:', {arm: round(max(ok[(c, arm)]['wall_polyselect'] for c in ids if (c, arm) in ok), 1) for arm in ARMS if sum((c, arm) in ok for c in ids) > 0})
print('\nroot-opt kills / candidates done below nrkeep (per run)')
for arm in ARMS:
    for cid in ids:
        r = ok.get((cid, arm))
        if r and (r.get('ropt_killed') or r.get('ropt_tail_skipped') or (r.get('n_ropt_done') or 0) < r['nrkeep']):
            print('  %s %-4s B=%-6s wall %5.1f st1 %5.1f ropt %5.1f nrkeep %2d done %s killed=%s skipped=%s' % (cid, arm, r['budget_arm'], r['wall_polyselect'], r['wall_stage1'], r['wall_ropt'], r['nrkeep'], r.get('n_ropt_done'), r.get('ropt_killed'), r.get('ropt_tail_skipped')))
print('\nstage-1 model wall = 2.9 + 5.45*ceil(F/4): mean residual per arm')
for arm in ARMS:
    rs = [r for r in ok.values() if r['arm'] == arm]
    if rs:
        print('  %-4s %+6.2f (n=%d)' % (arm, np.mean([r['wall_stage1'] - (2.9 + 5.45 * math.ceil(r['n_stage1_files'] / 4)) for r in rs]), len(rs)))
json.dump(out, open(os.path.join(RAW, 'analysis_c%d.json' % SIZE), 'w'), default=float)
