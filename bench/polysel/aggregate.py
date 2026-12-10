#!/usr/bin/env python3
"""summary.tsv-style cells -> per (size, budget multiple, engine): windows, wall/budget, mean ratios to CADO of the same window."""
import json, os, re, collections, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
last = {}
for l in open(os.path.join(HERE, 'cells.jsonl')):
    r = json.loads(l); last[(r['name'], r['mult'], r['window'], r['engine'])] = r
cado = {k[:3]: r for k, r in last.items() if k[3] == 'cado'}
RUNS = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'third_party', 'work', 'polysel', 'runs')


def sizeopt_wall(r):
    """CADO's stage-1 + size-opt phase wall (the part a hybrid keeps), from the driver's log of that cell."""
    f = os.path.join(RUNS, '%s_x%g_w%d' % (r['name'], r['mult'], r['window']), 'cado.stdout')
    m = re.search(r'size-opt stopped after (?:(\d+)m(\d+)s|([\d.]+) s|(\d+)h(\d+)m)', open(f).read()) if os.path.exists(f) else None
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2)) if m.group(1) else float(m.group(3)) if m.group(3) else int(m.group(4)) * 3600 + int(m.group(5)) * 60

agg = collections.defaultdict(list)
for (n, m, w, e), r in sorted(last.items()):
    c = cado.get((n, m, w))
    if not c or not r.get('E_pick'):
        agg[(n, m, e)].append(None); continue
    w = r['wall']
    if e == 'hyb-b' and sizeopt_wall(r):
        w = sizeopt_wall(r) + r['wall']
    agg[(n, m, e)].append({'wall': w, 'budget': r['budget'],
                           'E': r['E_pick'], 'Er': r['E_pick'] / c['E_pick'],
                           'ur': r['urel_per_q'] / c['urel_per_q'] if r.get('urel_per_q') and c.get('urel_per_q') else None,
                           'sr': r['sec_per_urel'] / c['sec_per_urel'] if r.get('sec_per_urel') and c.get('sec_per_urel') else None})
print('size  x  engine   win ok  wall/budget  E_vs_cado(mean [min..max])  urel/q_vs_cado  sec/urel_vs_cado')
for (n, m, e), v in sorted(agg.items(), key=lambda t: (int(t[0][0][1:]), t[0][1], ['cado','ms-cpu','ms-gpu','hyb-a','hyb-b','ms-gpu-s55','hyb-a-s55'].index(t[0][2]))):
    ok = [x for x in v if x]
    if not ok:
        print('%-5s %g  %-7s  %d  0   (no polynomial)' % (n, m, e, len(v))); continue
    f = lambda k: [x[k] for x in ok if x.get(k)]
    er, ur, sr = f('Er'), f('ur'), f('sr')
    print('%-5s %g  %-7s  %d  %d   %.2f      %.3f [%.2f..%.2f]     %.3f     %.3f' % (
        n, m, e, len(v), len(ok), st.mean(x['wall'] / x['budget'] for x in ok), st.mean(er), min(er), max(er),
        st.mean(ur) if ur else float('nan'), st.mean(sr) if sr else float('nan')))
