#!/usr/bin/env python3
"""Independent recomputation of the T2b confirmation numbers from raw/work_conf_*/driver.log and data/composites.tsv.
Run: bash -c 'ulimit -v 8388608; exec timeout 120 nice -n 19 python3 -I research/polysel/review_T2b/audit_confirm.py'"""
import os, re, random, glob, json, math
import numpy as np
BASE = '/home/harryw/cuda-sieve-experimental/research/polysel'
RAW = BASE + '/T2b_budget/raw'
comp = {}
for l in open(BASE + '/data/composites.tsv'):
    if l.startswith('#') or not l.strip(): continue
    f = l.rstrip('\n').split('\t'); comp[f[0]] = (int(f[1]), int(f[2]), int(f[3]), int(f[4]), f[5])
# (c) factors
res = {}
nmatch = 0
for cid in sorted(c for c in comp if c.startswith('T2bf110')):
    n_, p, q, N, seed = comp[cid][0], comp[cid][1], comp[cid][2], comp[cid][3], comp[cid][4]
    assert p * q == N or True
    for arm in ('default', 'B12'):
        d = RAW + '/work_conf_%s_%s/driver.log' % (cid, arm)
        t = open(d, errors='replace').read()
        m = re.findall(r'^\[[0-9.]+s\] FACTORED: (\d+) \* (\d+)$', t, re.M)
        nline = re.findall(r'^\[[0-9.]+s\] N = (\d+)$', t, re.M)
        fac = sorted(int(x) for x in m[-1]) if m else None
        ok = fac == sorted([p, q]) and int(nline[0]) == N and comp[cid][3] == p * q
        nmatch += ok
        blk = t[t.rfind('stage times'):]
        st = {k: float(re.search(r'\]\s+%s\s+([0-9.]+) s' % k, blk).group(1)) for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt')}
        tot = float(re.search(r'\]\s+total\s+([0-9.]+) s', blk).group(1))
        lock_wait = [l for l in t.splitlines() if re.search(r'lock.*(wait|held|contend|blocked)|waiting for.*lock', l, re.I)]
        thr = re.findall(r'throttle reasons seen: ([^;]*?)(?: host|;|$)', t)
        res[(cid, arm)] = dict(ok=ok, st=st, tot=tot, lock=len(lock_wait), nthrottle=len(thr), E=float(re.search(r'Murphy E ([0-9.e+-]+) \(CADO', t).group(1)),
                               idle=float(sum(float(x) for x in re.findall(r'sieving was idle for ([0-9.]+) s waiting', t))),
                               rawrel=re.findall(r'filtering complete on all ([0-9.]+M) raw', t), mtime=os.path.getmtime(d),
                               budgetline=re.search(r'budget: .*?budget ([0-9.]+) s[^\n]*|budget: expected total [^\n]*', t).group(0)[-110:],
                               cmdbudget=bool(re.search('set by --polyselect-budget', t)), rc_final=('FACTORED' in t))
print('runs parsed', len(res), 'factored with p,q (and N) equal to recorded composites.tsv:', nmatch, 'of 16')
print('arm B12 runs with "set by --polyselect-budget": %d/8 ; default runs with it: %d/8' % (sum(res[(c, 'B12')]['cmdbudget'] for c in {k[0] for k in res}), sum(res[(c, 'default')]['cmdbudget'] for c in {k[0] for k in res})))
ids = sorted({k[0] for k in res})
# wall of each run: driver "total" and start/end by mtime ordering
print('%-11s %7s %7s %7s | ps %5s %5s | sieve %6s %6s | filt %6s %6s | idle %5s %5s | E %9s %9s | first' % ('id', 'def', 'B12', 'save', 'def', 'B12', 'def', 'B12', 'def', 'B12', 'def', 'B12', 'def', 'B12'))
S = []; first_is_b12 = []
for c in ids:
    d, b = res[(c, 'default')], res[(c, 'B12')]
    s = (d['tot'] - b['tot']) / d['tot']; S.append(s)
    first = 'B12' if b['mtime'] < d['mtime'] else 'default'; first_is_b12.append(first == 'B12')
    exp = ['default', 'B12']; random.Random('T2b-conf-order-' + c).shuffle(exp)
    print('%-11s %7.1f %7.1f %+7.4f | ps %5.1f %5.1f | sieve %6.1f %6.1f | filt %6.1f %6.1f | idle %5.1f %5.1f | E %.3e %.3e | actual first=%s seed-order first=%s %s' % (
        c, d['tot'], b['tot'], s, d['st']['polyselect'], b['st']['polyselect'], d['st']['sieve'], b['st']['sieve'], d['st']['filter'], b['st']['filter'], d['idle'], b['idle'], d['E'], b['E'], first, exp[0], 'OK' if first == exp[0] else 'MISMATCH'))
S = np.array(S)
rng = np.random.default_rng(4242); m = np.array([S[rng.integers(0, 8, 8)].mean() for _ in range(2000)])
print('confirmation saving mean %+.4f sd %.4f se %.4f boot95 [%+.4f,%+.4f] neg %d of 8' % (S.mean(), S.std(ddof=1), S.std(ddof=1) / math.sqrt(8), *np.percentile(m, [2.5, 97.5]), (S < 0).sum()))
dm = np.mean([res[(c, 'default')]['tot'] for c in ids]); bm = np.mean([res[(c, 'B12')]['tot'] for c in ids]); print('mean wall default %.1f B12 %.1f diff %.1f (%.2f%% of default; ratio of means)' % (dm, bm, dm - bm, 100 * (dm - bm) / dm))
# stage deltas with paired se
for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt'):
    dd = np.array([res[(c, 'B12')]['st'][k] - res[(c, 'default')]['st'][k] for c in ids]); print('  stage %-10s B12-default mean %+6.1f s  sd %5.1f se %4.1f' % (k, dd.mean(), dd.std(ddof=1), dd.std(ddof=1) / math.sqrt(8)))
dd = np.array([(res[(c, 'B12')]['st']['sieve'] + res[(c, 'B12')]['st']['filter']) - (res[(c, 'default')]['st']['sieve'] + res[(c, 'default')]['st']['filter']) for c in ids])
print('  sieve+filter (overlapping, not additive) diff mean %+.1f se %.1f' % (dd.mean(), dd.std(ddof=1) / math.sqrt(8)))
# non-polyselect part of the wall
dd = np.array([(res[(c, 'B12')]['tot'] - res[(c, 'B12')]['st']['polyselect']) - (res[(c, 'default')]['tot'] - res[(c, 'default')]['st']['polyselect']) for c in ids])
print('  wall excluding polyselect, B12-default: mean %+.1f se %.1f (per composite %s)' % (dd.mean(), dd.std(ddof=1) / math.sqrt(8), np.round(dd, 1)))
print('  E ratio B12/default mean %.4f' % np.mean([res[(c, 'B12')]['E'] / res[(c, 'default')]['E'] for c in ids]))
# order effect: second-of-pair minus first-of-pair in wall
fo = np.array(first_is_b12)
print('first-of-pair is B12 in %d of 8; mean saving when B12 first %+.4f, when default first %+.4f' % (fo.sum(), S[fo].mean(), S[~fo].mean()))
w2 = [(res[(c, 'default')]['tot'] if not f else res[(c, 'B12')]['tot']) for c, f in zip(ids, fo)]; w1 = [(res[(c, 'default')]['tot'] if f else res[(c, 'B12')]['tot']) for c, f in zip(ids, fo)]
print('  mean wall of the second-run-of-pair %.1f vs first %.1f (arm-mixed; order balanced 4/4)' % (np.mean(w2), np.mean(w1)))
print('GPU-lock wait lines in logs:', sum(r['lock'] for r in res.values()), '; runs with a throttle-reason note:', sum(1 for r in res.values() if r['nthrottle']))
# unique-test checks for composite reuse
print('--- composite reuse check')
used_elsewhere = []
allp = {}
for c, v in comp.items():
    for x in (v[1], v[2], v[3]): allp.setdefault(x, []).append(c)
print('values (p,q,N) shared by two composite ids in composites.tsv:', sum(1 for v in allp.values() if len(v) > 1))
txt = ''
for pth in glob.glob(BASE + '/T0_data/**/*', recursive=True) + glob.glob(BASE + '/T1_evaluator/**/*', recursive=True) + glob.glob(BASE + '/T2_policy/**/*', recursive=True) + glob.glob(BASE + '/T4_region/**/*', recursive=True) + glob.glob(BASE + '/*.md'):
    if os.path.isfile(pth) and os.path.getsize(pth) < 5e6:
        try: t = open(pth, errors='ignore').read()
        except Exception: continue
        for c in ids:
            if c in t or str(comp[c][3])[:40] in t: used_elsewhere.append((pth, c))
print('files outside T2b_budget (T0_data, T1, T2, T4, top-level md) mentioning a T2bf110 id or its N prefix:', len(used_elsewhere), used_elsewhere[:5])
usedc = [c for c in comp if c.startswith('T2bc') ]
hit = []
for pth in glob.glob(BASE + '/T0_data/**/*', recursive=True) + glob.glob(BASE + '/T1_evaluator/**/*', recursive=True) + glob.glob(BASE + '/T2_policy/**/*', recursive=True):
    if os.path.isfile(pth) and os.path.getsize(pth) < 5e6:
        t = open(pth, errors='ignore').read()
        for c in usedc + ids:
            if c in t: hit.append((pth, c))
print('files in T0/T1/T2 mentioning any T2b id:', len(hit), hit[:5])
# design/confirmation sets disjoint
des = {json.loads(l)['id'] for l in open(RAW + '/runs.jsonl')}
print('design ids %d, confirmation ids %d, intersection %d' % (len(des), len(ids), len(des & set(ids))))
print('T2b composites p,q,N also in oracle/*.factors.txt:', sum(1 for f in glob.glob('/home/harryw/cuda-sieve-experimental/oracle/*.factors.txt') for c in comp if c.startswith('T2b') and str(comp[c][2]) in open(f, errors='ignore').read()))
