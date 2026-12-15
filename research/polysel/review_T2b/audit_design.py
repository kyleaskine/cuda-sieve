#!/usr/bin/env python3
"""Independent recomputation of the T2b design-stage numbers from raw/runs.jsonl (does not import the author's scripts).
Run: bash -c 'ulimit -v 8388608; exec timeout 120 nice -n 19 python3 -I research/polysel/review_T2b/audit_design.py'"""
import json, math, os, random, re
import numpy as np
R = '/home/harryw/cuda-sieve-experimental/research/polysel/T2b_budget/raw'
recs = [json.loads(l) for l in open(R + '/runs.jsonl')]
print('records', len(recs), 'failed', sum(1 for r in recs if r.get('failed')), 'retries(attempts>1)', sum(1 for r in recs if len(r.get('attempts', [])) > 1),
      'budget_eff!=req', sum(1 for r in recs if r['budget_effective'] != r['budget_requested']), 'retry_half', sum(r['retry_half_budget'] for r in recs))
D = {(r['id'], r['arm']): r for r in recs}
ids = sorted({k[0] for k in D})
print('composites', len(ids), 'arms per composite', sorted({sum(1 for a in ('A6', 'A12', 'A20', 'A34', 'R34') if (c, a) in D) for c in ids}))
yv = lambda r: r['yield']['wall_bench'] / r['yield']['unique']
OTHER, SIEVE = 141.4, 109.2
def job(r, base): return r['wall_polyselect'] + OTHER + SIEVE * yv(r) / yv(base)
def saving(arm, comps=ids, f=job):
    return np.array([(f(D[(c, 'A34')], D[(c, 'A34')]) - f(D[(c, arm)], D[(c, 'A34')])) / f(D[(c, 'A34')], D[(c, 'A34')]) for c in comps if (c, arm) in D])
def boot(x, seed=777, B=2000):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]); return np.percentile(m, [2.5, 97.5])
def rep(name, s):
    lo, hi = boot(s)
    print('%-34s n=%2d mean %+.4f sd %.4f se %.4f boot95 [%+.4f,%+.4f] neg %d' % (name, len(s), s.mean(), s.std(ddof=1), s.std(ddof=1) / math.sqrt(len(s)), lo, hi, (s < 0).sum()))
for a in ('A6', 'A12', 'A20', 'R34'):
    rep('job-model saving ' + a, saving(a))
rep('A12 first 12 comps', saving('A12', ids[:12]))
rep('A12 last 12 comps', saving('A12', ids[12:]))
# components of the A12 saving
a12 = [D[(c, 'A12')] for c in ids]; a34 = [D[(c, 'A34')] for c in ids]
print('mean wall_polyselect A12 %.2f A34 %.2f R34 %.2f' % (np.mean([r['wall_polyselect'] for r in a12]), np.mean([r['wall_polyselect'] for r in a34]), np.mean([D[(c, 'R34')]['wall_polyselect'] for c in ids[:12]])))
print('mean spu ratio A12/A34 %.4f ; mean E ratio %.4f' % (np.mean([yv(x) / yv(y) for x, y in zip(a12, a34)]), np.mean([x['E'] / y['E'] for x, y in zip(a12, a34)])))
print('decomposition of mean A12 saving: poly-time part %.4f, yield part %.4f (fractions of job(A34))' % (
    np.mean([(y['wall_polyselect'] - x['wall_polyselect']) / job(y, y) for x, y in zip(a12, a34)]),
    np.mean([-SIEVE * (yv(x) / yv(y) - 1) / job(y, y) for x, y in zip(a12, a34)])))
# R34 vs A34: how often is the chosen polynomial identical (deterministic CADO) -> noise floor does not include pool randomness
same = sum(1 for c in ids[:12] if D[(c, 'R34')]['E'] == D[(c, 'A34')]['E'])
print('R34 chose the same polynomial E as A34 on %d of 12 composites' % same)
same12 = sum(1 for c in ids if D[(c, 'A12')]['E'] == D[(c, 'A34')]['E']); print('A12 same E as A34 on %d of 24' % same12)
# alternative model: sieve-stage sensitivity halved (real runs show sieve stage dominated by nc1 waits)
for k in (1.0, 0.5, 0.0):
    f = lambda r, base, k=k: r['wall_polyselect'] + OTHER + k * SIEVE * yv(r) / yv(base) + (1 - k) * SIEVE
    rep('A12 saving, sieve sensitivity x%.1f' % k, saving('A12', f=f))
# plan order vs execution order
plan = json.load(open(R + '/plan.json'))
log = [l for l in open(R + '/campaign.log') if re.match(r'\S+ \S+ T2b', l)]
ran = [(l.split()[2], l.split()[3]) for l in log if 'wall' in l and 'ERROR' not in l]
print('plan length', len(plan), 'executed', len(ran), 'order of executed == plan order:', [tuple(p) for p in plan] == ran)
# is plan reproducible from the stated seed?
ok = True
for i, c in enumerate(ids):
    arms = ['A6', 'A12', 'A20', 'A34'] + (['R34'] if i < 12 else []); random.Random('T2b-order-' + c).shuffle(arms)
    ok &= [p[1] for p in plan if p[0] == c] == arms
print('plan reproduces from seed T2b-order-<id>:', ok)
# position effect: position within composite vs yield wall and poly wall residual
pos = {}
for c in ids:
    for i, a in enumerate([p[1] for p in plan if p[0] == c]): pos[(c, a)] = i
x = [(pos[k], D[k]['yield']['wall_bench'] / np.mean([D[(k[0], a)]['yield']['wall_bench'] for a in ('A6', 'A12', 'A20', 'A34')])) for k in D]
print('corr(position in composite, yield wall relative to composite mean) = %.3f' % np.corrcoef([a for a, b in x], [b for a, b in x])[0, 1])
print('A34 position mean %.2f (A12 %.2f)' % (np.mean([pos[(c, 'A34')] for c in ids]), np.mean([pos[(c, 'A12')] for c in ids])))
# machine load at start per arm
for a in ('A6', 'A12', 'A20', 'A34', 'R34'):
    print('load1 at start %-3s mean %.2f' % (a, np.mean([D[k]['load_start'][0] for k in D if k[1] == a])), ' concurrent heavy proc seen in top ps lines: %d of %d' % (
        sum(1 for k in D if k[1] == a and any(('score_c110' in s or 'campaign' in s.split('python3')[-1]) and float(s.split()[0]) > 50 and 'polysel_one' not in s for s in D[k]['ps_start'])), sum(1 for k in D if k[1] == a)))
# nrkeep / ropt effort per arm from messages
for a in ('A6', 'A12', 'A20', 'A34'):
    r = D[(ids[0], a)]; print(a, [m for _, m in r['msgs'] if m.startswith('CADO polyselect')][0][60:260])
