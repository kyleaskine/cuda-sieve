#!/usr/bin/env python3
"""Merge per-composite files into raw/c<D>.jsonl (one line per root-optimised candidate) and print a summary.
usage: aggregate.py SIZE [SIZE...]   (cheap; safe to re-run at any time; partial composites are included as they stand)"""
import glob, json, math, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t0lib
from t0lib import wdir, jload


def main():
    for D in map(int, sys.argv[1:]):
        out, comps_summary = [], []
        for c in t0lib.composites(D):
            w = wdir(c['id'])
            se, ro = jload(os.path.join(w, 'search.json')), jload(os.path.join(w, 'ropt.json'))
            if not se or not ro or not os.path.exists(os.path.join(w, 'cands.jsonl')):
                continue
            ys = {}
            for fn in sorted(glob.glob(os.path.join(w, 'y', 'p*_r*.json'))):
                y = jload(fn)
                ys.setdefault(y['pool_index'], []).append(y)
            sel = jload(os.path.join(w, 'yield_sel.json')) or {}
            comp = {'composite': c['id'], 'digits': D, 'N': str(c['N']), 'budget_1x': se['budget'],
                    'pool_size': se['n_sizeopt_pool'], 'wall_stage1_sopt': se['wall_stage1_sopt'],
                    'wall_driver_ropt': se['wall_driver_ropt'], 'wall_search_total': se['wall_search_total'],
                    'wall_ropt_table': ro['wall_ropt_extended'], 'wall_ropt_phase': ro['wall_phase_total'],
                    'driver_nrkeep': se['driver_nrkeep'], 'driver_E': se['driver_E_ropt'], 'host_load1': se['host_load1'],
                    'n_ropt_ok': ro['n_ropt_ok'], 'failed': os.path.exists(os.path.join(w, 'FAILED'))}
            n_y = 0
            for l in open(os.path.join(w, 'cands.jsonl')):
                r = json.loads(l)
                r.update({k: comp[k] for k in ('budget_1x', 'wall_stage1_sopt', 'wall_driver_ropt', 'wall_ropt_table', 'driver_E')})
                r['N'] = comp['N']
                i = r['pool_index']
                yl = ys.get(i, [])
                r['yield_kind'] = ('top15' if i in sel.get('top', []) else 'rand5' if i in sel.get('rand', []) else None)
                r['yields'] = [{k: y.get(k) for k in ('rep', 'raw', 'unique', 'q_width', 'wall_bench', 'wall_yield_py', 'sec_per_urel', 'urel_per_q', 'rc_bench')} for y in yl]
                first = next((y for y in yl if y['rep'] == 0 and y.get('unique')), None)
                r['yield_unique'] = first['unique'] if first else None
                r['yield_sec_per_urel'] = first['sec_per_urel'] if first else None
                n_y += first is not None
                out.append(r)
            comp['n_yield'] = n_y
            comps_summary.append(comp)
        fn = os.path.join(t0lib.RAW, 'c%d.jsonl' % D)
        with open(fn + '.tmp', 'w') as f:
            for r in out:
                f.write(json.dumps(r) + '\n')
        os.replace(fn + '.tmp', fn)
        with open(os.path.join(t0lib.RAW, 'c%d_composites.json' % D), 'w') as f:
            json.dump(comps_summary, f, indent=1)
        print('c%d: %d composites with a table, %d candidate lines, %d with yield (of %d with a yield plan)' % (
            D, len(comps_summary), len(out), sum(1 for r in out if r['yield_unique']), sum(1 for r in out if r['yield_kind'])))
        if comps_summary:
            def ms(k):
                v = [c[k] for c in comps_summary]
                return '%s mean %.1f sd %.1f min %.1f max %.1f' % (k, st.mean(v), st.pstdev(v), min(v), max(v))
            for k in ('pool_size', 'wall_stage1_sopt', 'wall_driver_ropt', 'wall_search_total', 'wall_ropt_table', 'n_ropt_ok', 'n_yield'):
                print('  ' + ms(k))
            ys = [r['yields'][0]['wall_bench'] for r in out if r['yields']]
            if ys:
                print('  yield wall_bench s: n %d mean %.2f sd %.2f max %.2f' % (len(ys), st.mean(ys), st.pstdev(ys), max(ys)))


main()
