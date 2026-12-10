#!/usr/bin/env python3
"""One cell of the comparison: SIZE x BUDGET-MULTIPLE x WINDOW, all engines, then the real sieve yield of each result.
usage: run_matrix.py NAME MULT WINDOW [--engines cado,ms-cpu,ms-gpu,hyb-a,hyb-b] [--no-yield]
Raw output: third_party/work/polysel/runs/<NAME>_x<MULT>_w<WINDOW>/<engine>/ ; one JSON line per engine is appended to
bench/polysel/cells.jsonl (committed, small).  Budget = MULT x the driver's 12% rule (gpunfs.polyselect_budget)."""
import argparse, json, math, os, subprocess, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import psel
gpunfs = psel.gpunfs
RUNS = os.path.join(psel.REPO, 'third_party', 'work', 'polysel', 'runs')
CELLS = os.path.join(HERE, 'cells.jsonl')
TCOEF = {100: 2.2, 110: 5.7, 120: 29.0, 135: 265.0, 150: 700.0}      # msieve CPU seconds per leading coefficient (measured, 1 thread)
GPU_NORM = {110: '5e16'}                                               # default stage-1 norm leaves the GPU path without hits at c110
GPU_WIN_OK = {100: True, 110: False, 120: True, 135: True, 150: True}


def sh(cmd, log=None):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if log:
        open(log, 'w').write(r.stdout + r.stderr)
    return r


def last_json(out):
    for l in reversed(out.strip().splitlines()):
        if l.startswith('{'):
            return json.loads(l)
    return None


def poly_key(path):
    # identical polynomials (same c*, Y*) share one yield run
    p, _ = gpunfs.parse_poly_file(path)
    return hashlib.md5(repr(sorted((k, v) for k, v in p.items() if k != 'skew')).encode()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('mult', type=float); ap.add_argument('window', type=int)
    ap.add_argument('--engines', default='cado,ms-cpu,ms-gpu,hyb-a,hyb-b')
    ap.add_argument('--no-yield', action='store_true')
    a = ap.parse_args()
    n = psel.number(a.name); d = gpunfs.ndigits(n)
    b1, _ = gpunfs.polyselect_budget(d, 8, True, 5.0, None, None)
    budget = b1 * a.mult
    cell = os.path.join(RUNS, '%s_x%g_w%d' % (a.name, a.mult, a.window))
    os.makedirs(cell, exist_ok=True)
    py = sys.executable
    res = {}
    for eng in a.engines.split(','):
        out = os.path.join(cell, eng)
        rec = None
        if eng == 'cado':
            r = sh([py, os.path.join(HERE, 'cado_run.py'), a.name, out, '--mult', str(a.mult), '--window', str(a.window)], cell + '/cado.stdout')
            j = json.load(open(out + '/result.json')) if os.path.exists(out + '/result.json') else None
            rec = {'engine': 'cado', 'wall': j['wall'], 'E_pick': j['E'], 'E_best_common': j['E'], 'budget': j['budget'],
                   'overrun': j['wall'] - j['budget'], 'nrkeep': j['nrkeep'], 'stop': j['stop'], 'poly': out + '/nfs.poly'}
        else:
            cmd = [py, os.path.join(HERE, 'ms_engine.py'), eng, a.name, out, '%.2f' % budget, '--window', str(a.window)]
            if eng == 'ms-cpu':
                k = max(2, math.ceil(1.1 * budget / TCOEF.get(d, 700.0)))
                cmd += ['--cpu-coeffs', str(k)]
            if eng in ('ms-gpu', 'hyb-a'):
                if d in GPU_NORM:
                    cmd += ['--stage1-norm', GPU_NORM[d]]
                if a.window:
                    prev = os.path.join(RUNS, '%s_x%g_w0' % (a.name, a.mult), 'ms-gpu', 'result.json')
                    last = json.load(open(prev)).get('ad_last') or 0
                    cmd += ['--min-coeff', str(last * a.window + 1)]
                nk = res['cado']['nrkeep'] if 'cado' in res else json.load(open(os.path.join(cell, 'cado', 'result.json')))['nrkeep']
                cmd += ['--nrkeep', str(nk)]
                if eng == 'hyb-a':
                    cmd += ['--reuse', os.path.join(cell, 'ms-gpu')]
            if eng == 'hyb-b':
                cmd += ['--cado-dir', os.path.join(cell, 'cado'), '--nrkeep', str(json.load(open(os.path.join(cell, 'cado', 'result.json')))['nrkeep'])]
            if eng.startswith('ms-gpu') and a.window and not GPU_WIN_OK[d]:
                continue
            r = sh(cmd, out + '.stdout')
            rec = last_json(r.stdout)
            if rec is None:
                rec = {'engine': eng, 'error': r.stderr[-300:]}
            rec['poly'] = out + '/best.poly' if os.path.exists(out + '/best.poly') else None
            if eng == 'hyb-b':
                rec['wall_total'] = json.load(open(os.path.join(cell, 'cado', 'result.json')))['wall'] + rec.get('wall', 0)
        rec.update({'name': a.name, 'mult': a.mult, 'window': a.window, 'budget': budget})
        res[eng] = rec
        print(json.dumps(rec), flush=True)
    if not a.no_yield:
        cache = {}
        for eng, rec in res.items():
            if not rec.get('poly') or not os.path.exists(rec['poly']):
                continue
            key = poly_key(rec['poly'])
            if key not in cache:
                r = sh([py, os.path.join(HERE, 'yield.py'), a.name, rec['poly'], os.path.join(cell, 'y_' + eng), '--tag', eng])
                f = r.stdout.strip().splitlines()[-1].split('\t') if r.stdout.strip() else []
                cache[key] = f
            f = cache[key]
            if len(f) >= 9:
                rec.update({'y_wall': float(f[3]), 'y_unique': int(f[5]), 'y_qwidth': int(f[6]), 'urel_per_q': float(f[7]),
                            'sec_per_urel': float(f[8]), 'E_yield': float(f[2])})
            print('yield', eng, f, flush=True)
    with open(CELLS, 'a') as fh:
        for rec in res.values():
            fh.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
