#!/usr/bin/env python3
"""T2b extra numbers (post-hoc descriptive, labelled as such in notes): pairwise differences between small arms, stage-1 timing from file mtimes, ropt vs k, confirmation per-stage sd."""
import json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(os.path.dirname(HERE), 'raw')
runs = {(r['id'], r['arm']): r for r in map(json.loads, open(os.path.join(RAW, 'runs.jsonl')))}
ids = sorted({k[0] for k in runs})
OTHER, SIEVE = 141.4, 109.2
spu = lambda r: r['yield']['wall_bench'] / r['yield']['unique']
def job(r, b): return r['wall_polyselect'] + OTHER + SIEVE * spu(r) / spu(b)
def sav(arm): return np.array([(job(runs[(c, 'A34')], runs[(c, 'A34')]) - job(runs[(c, arm)], runs[(c, 'A34')])) / job(runs[(c, 'A34')], runs[(c, 'A34')]) for c in ids])
S = {a: sav(a) for a in ('A6', 'A12', 'A20')}
rng = np.random.default_rng(20261209)
print('pairwise paired differences of savings (mean, se, boot95):')
for a, b in (('A12', 'A20'), ('A12', 'A6'), ('A20', 'A6')):
    d = S[a] - S[b]; m = np.array([d[rng.integers(0, 24, 24)].mean() for _ in range(2000)])
    print('  %s - %s: %+.4f se %.4f [%+.4f, %+.4f]' % (a, b, d.mean(), d.std(ddof=1) / math.sqrt(24), *np.percentile(m, [2.5, 97.5])))
print('decomposition per arm, seconds (mean over composites): polyselect wall saved vs A34, sieve increase (109.2 x (spu ratio - 1))')
for arm in ('A6', 'A12', 'A20', 'R34'):
    cs = [c for c in ids if (c, arm) in runs]
    w = np.mean([runs[(c, 'A34')]['wall_polyselect'] - runs[(c, arm)]['wall_polyselect'] for c in cs])
    sv = np.mean([SIEVE * (spu(runs[(c, arm)]) / spu(runs[(c, 'A34')]) - 1) for c in cs])
    print('  %-4s wall saved %+6.2f s, sieve cost %+6.2f s, net %+6.2f s (n=%d)' % (arm, w, sv, w - sv, len(cs)))
print('spu ratio from unique only (wall fixed): ', {a: round(float(np.mean([runs[(c, 'A34')]['yield']['unique'] / runs[(c, a)]['yield']['unique'] for c in ids])), 4) for a in ('A6', 'A12', 'A20')})
# stage-1 timing
print('\nstage-1 file completion times (s from start, sorted), mean per rank, by arm; mean wall_stage1; ads per file:')
for arm in ('A6', 'A12', 'A20', 'A34'):
    rs = [runs[(c, arm)] for c in ids]
    T = [[t for t, _ in r['stage1_files']] for r in rs]
    ad = []
    for r in rs:
        ad += [int(re.search(r'(\d+)-(\d+)$', n).group(2)) - int(re.search(r'(\d+)-(\d+)$', n).group(1)) for _, n in r['stage1_files']]
    print(' %-4s files mean %.1f; first file %.2f s (sd %.2f); rank means: %s ; ad-span per file (incr 60 -> ads): %s' % (
        arm, np.mean([len(t) for t in T]), np.mean([t[0] for t in T]), np.std([t[0] for t in T], ddof=1),
        ' '.join('%.1f' % np.mean([t[i] for t in T if len(t) > i]) for i in range(0, 16, 1) if any(len(t) > i for t in T)), sorted(set(ad))))
# mean time between rounds from A34: file ranks 4,8,12 (0-based 3,7,11) 
T = [[t for t, _ in runs[(c, 'A34')]['stage1_files']] for c in ids if len(runs[(c, 'A34')]['stage1_files']) >= 12]
if T:
    print(' A34 mean completion times of files 1..14: ', ' '.join('%.1f' % np.mean([t[i] for t in T]) for i in range(12)))
# ropt vs k
print('\nroot-opt wall by arm and k done (mean wall, n):')
import collections
g = collections.defaultdict(list)
for r in runs.values():
    g[(r['arm'], r.get('n_ropt_done'), r['poly_budget']['stop'].count('killed') > 0)].append(r['wall_ropt'])
for k in sorted(g, key=lambda x: (x[0], x[1] or 0, x[2])):
    print('  %-4s k=%s killed=%s: mean %.2f sd %.2f n=%d' % (k[0], k[1], k[2], np.mean(g[k]), np.std(g[k], ddof=1) if len(g[k]) > 1 else 0, len(g[k])))
# ropt wall for not-killed, complete batch
print('\nroot-opt, completed batches only (not killed, all nrkeep done): mean wall by arm:')
for arm in ('A6', 'A12', 'A20', 'A34', 'R34'):
    x = [r['wall_ropt'] for r in runs.values() if r['arm'] == arm and r['n_ropt_done'] == r['nrkeep']]
    print('  %-4s n=%d mean %.2f sd %.2f' % (arm, len(x), np.mean(x), np.std(x, ddof=1)))
# CADO start: wall_stage1 vs files
print('\nfraction of runs where the batch was killed at the hard limit: ', {a: sum('killed' in runs[(c, a)]['poly_budget']['stop'] for c in ids) for a in ('A6', 'A12', 'A20', 'A34')})
# confirmation extras
conf = {(r['id'], r['arm']): r for r in map(json.loads, open(os.path.join(RAW, 'conf.jsonl')))}
def st(cid, arm, k):
    t = open(os.path.join(RAW, 'work_conf_%s_%s' % (cid, arm), 'driver.log'), errors='replace').read()
    blk = t[t.rfind('stage times'):]
    return float(re.search(r'\n\S*\s+%s\s+([0-9.]+) s' % k, blk).group(1))
for k in ('sieve', 'filter', 'polyselect'):
    d = np.array([st('T2bf110_%02d' % i, 'B12', k) - st('T2bf110_%02d' % i, 'default', k) for i in range(8)])
    print('confirmation stage %-10s B12 - default per composite: %s  mean %+.1f sd %.1f se %.1f' % (k, ' '.join('%+.0f' % x for x in d), d.mean(), d.std(ddof=1), d.std(ddof=1) / math.sqrt(8)))
Ed = np.array([float(conf[('T2bf110_%02d' % i, 'default')]['poly_E']) for i in range(8)]); Eb = np.array([float(conf[('T2bf110_%02d' % i, 'B12')]['poly_E']) for i in range(8)])
print('confirmation CADO E: default mean %.3e, B12 mean %.3e, ratio of means %.4f, mean paired ratio %.4f' % (Ed.mean(), Eb.mean(), Eb.mean() / Ed.mean(), (Eb / Ed).mean()))
