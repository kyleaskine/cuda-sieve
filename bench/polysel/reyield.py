#!/usr/bin/env python3
"""Re-run the sieve yield (fresh factor base) for cells.jsonl rows that have a polynomial but a zero/invalid yield
(or all rows matching --name/--mult/--engine), appending the corrected row (a later line replaces an earlier one)."""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'third_party', 'work', 'polysel', 'runs')
ap = argparse.ArgumentParser(); ap.add_argument('--zero', action='store_true'); ap.add_argument('--name'); ap.add_argument('--engine')
a = ap.parse_args()
last = {}
for l in open(os.path.join(HERE, 'cells.jsonl')):
    r = json.loads(l); last[(r['name'], r['mult'], r['window'], r['engine'])] = r
for k, r in sorted(last.items()):
    if not r.get('poly') or not os.path.exists(r['poly']):
        continue
    if a.zero and r.get('y_unique', 1) != 0:
        continue
    if a.name and r['name'] != a.name or a.engine and r['engine'] != a.engine:
        continue
    cell = os.path.join(RUNS, '%s_x%g_w%d' % (r['name'], r['mult'], r['window']))
    p = subprocess.run([sys.executable, os.path.join(HERE, 'yield.py'), r['name'], r['poly'], os.path.join(cell, 'y_' + r['engine']), '--tag', r['engine']],
                       capture_output=True, text=True)
    f = p.stdout.strip().splitlines()[-1].split('\t')
    if len(f) >= 9 and int(f[5]) > 0:
        r.update({'y_wall': float(f[3]), 'y_unique': int(f[5]), 'y_qwidth': int(f[6]), 'urel_per_q': float(f[7]),
                  'sec_per_urel': float(f[8]), 'E_yield': float(f[2])})
        open(os.path.join(HERE, 'cells.jsonl'), 'a').write(json.dumps(r) + '\n')
    print(k, f)
