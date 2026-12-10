#!/usr/bin/env python3
"""cells.jsonl -> summary.tsv (and a readable table on stdout)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
allrows = [json.loads(l) for l in open(os.path.join(HERE, 'cells.jsonl'))]
last = {}                       # a later line for the same (size, budget, window, engine) replaces an earlier one (re-runs)
for r in allrows:
    last[(r['name'], r['mult'], r['window'], r['engine'])] = r
rows = list(last.values())
cols = ['name', 'mult', 'window', 'engine', 'budget', 'wall', 'overrun', 'E_pick', 'E_best_common', 'urel_per_q', 'sec_per_urel',
        'hits', 'ms_entries', 'ad_last', 'p_blocks', 'ropt_cands', 'cado_pool', 'wall_total', 'stop']
base = {}
for r in rows:
    if r['engine'] == 'cado':
        base[(r['name'], r['mult'], r['window'])] = r
out = ['\t'.join(cols + ['E_vs_cado', 'urel_vs_cado', 'secperurel_vs_cado'])]
for r in rows:
    b = base.get((r['name'], r['mult'], r['window']))
    x = []
    for c in cols:
        v = r.get(c)
        x.append('' if v is None else ('%.4g' % v if isinstance(v, float) else str(v)))
    def rat(k):
        return '%.3f' % (r[k] / b[k]) if b and r.get(k) and b.get(k) else ''
    x += [rat('E_pick'), rat('urel_per_q'), rat('sec_per_urel')]
    out.append('\t'.join(x))
open(os.path.join(HERE, 'summary.tsv'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
