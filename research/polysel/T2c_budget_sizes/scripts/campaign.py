#!/usr/bin/env python3
"""T2c resumable campaign (adapted from T2b).  usage: campaign.py SIZE [--tmax SECS] [--only ID]   SIZE = 100 or 120   (one tool call, <= 10 min; run it as
  timeout 595 python3 scripts/campaign.py --tmax 450      -- NOT under ulimit: the yield step needs CUDA; the polyselect step is wrapped inside).
Per (composite, arm): polyselect (polysel_one.py under `ulimit -v 8388608; timeout; nice -n 19`) then yield (yieldwrap.py, takes the GPU lock itself).
Results: raw/runs.jsonl (one line per finished run), work files under raw/work_<id>_<arm>/ (git-ignored).  raw/READY when all runs are done."""
import argparse, json, os, random, re, subprocess, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
T2B = os.path.dirname(HERE)
RAW = os.path.join(T2B, 'raw')
SIZE = None   # set in main()
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/T0_data/scripts')
import t0lib
BUDGETS = {100: {'D': 15.0, 'S': 5.25, 'M': 9.0, 'XS': 3.0, 'RD': 15.0},
           120: {'D': 82.8, 'S': 28.98, 'M': 49.68, 'RD': 82.8}}
BUDGET = {}
MARGIN = {100: 110, 120: 150}      # seconds that must be left in a call slice to start another run


def plan():
    p = os.path.join(RAW, 'plan_c%d.json' % SIZE)
    if os.path.exists(p):
        return json.load(open(p))
    items = []
    for i in range(24):
        cid = 'T2cc%d_%02d' % (SIZE, i)
        arms = [a for a in BUDGETS[SIZE] if a != 'RD'] + (['RD'] if i < 12 else [])
        random.Random('T2c-order-' + cid).shuffle(arms)
        items += [[cid, a] for a in arms]
    json.dump(items, open(p, 'w'))
    return items


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(RAW, 'campaign_c%d.log' % SIZE), 'a') as f:
        f.write(line + '\n')


def done_keys():
    s = set()
    p = os.path.join(RAW, 'runs_c%d.jsonl' % SIZE)
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            s.add((r['id'], r['arm']))
    return s


def do_yield(cid, arm, w, poly):
    yd = os.path.join(w, 'y')
    os.makedirs(yd, exist_ok=True)
    pf = os.path.join(w, 'cand.poly')
    n = t0lib.get(cid)['N']
    open(pf, 'w').write(t0lib.psel.poly_text(poly, n))
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, os.path.join(t0lib.HERE, 'yieldwrap.py'), cid, pf, yd, '--tag', arm],
                       capture_output=True, text=True, timeout=400)
    out = {'rc_yield_py': p.returncode, 'wall_outer': time.monotonic() - t0}
    line = (p.stdout.strip().splitlines() or [''])[-1].split('\t')
    try:
        out.update(wall_yield_py=float(line[3]), raw=int(line[4]), unique=int(line[5]), q_width=int(line[6]), rc_bench=line[9])
        bo = open(os.path.join(yd, 'bench.out')).read()
        m = re.findall(r'driver wall clock\s+([0-9.]+) s', bo)
        out['wall_bench'] = float(m[-1]) if m else None
    except Exception as e:  # noqa
        out['error'] = 'parse: %r; stderr tail: %s' % (e, p.stderr[-300:])
    for f in ('yield.rels', 'alg.roots1', 'yield.rels.part', 'yield.rels.runlog'):
        try:
            os.remove(os.path.join(yd, f))
        except OSError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', type=int, choices=(100, 120))
    ap.add_argument('--tmax', type=float, default=450); ap.add_argument('--only')
    a = ap.parse_args()
    global SIZE
    SIZE = a.size
    BUDGET.update(BUDGETS[SIZE])
    T0 = time.time()
    left = lambda: a.tmax - (time.time() - T0)
    items = plan()
    for cid, arm in items:
        if a.only and cid != a.only:
            continue
        if (cid, arm) in done_keys():
            continue
        if left() < MARGIN[SIZE]:
            log('time slice used up; stopping')
            return
        w = os.path.join(RAW, 'work_c%d_%s_%s' % (SIZE, cid, arm))
        psj, yj = os.path.join(w, 'ps.json'), os.path.join(w, 'y.json')
        try:
            if not os.path.exists(psj):
                os.makedirs(w, exist_ok=True)
                ok, attempts = False, []
                for attempt in (1, 2):
                    tmp = os.path.join(w, 'ps.try%d.json' % attempt)
                    cmd = ['bash', '-c', 'ulimit -v 8388608; exec timeout 300 nice -n 19 python3 %s %s %s %s %s'
                           % (os.path.join(HERE, 'polysel_one.py'), cid, BUDGET[arm], os.path.join(w, 'ps'), tmp)]
                    pr = subprocess.run(cmd, capture_output=True, text=True)
                    attempts.append({'rc': pr.returncode, 'tail': (pr.stdout + pr.stderr)[-300:]})
                    if pr.returncode == 0 and os.path.exists(tmp):
                        r = json.load(open(tmp))
                        r['attempts'] = attempts
                        json.dump(r, open(psj, 'w'))
                        ok = True
                        break
                if not ok:
                    json.dump({'id': cid, 'arm': arm, 'failed': True, 'attempts': attempts}, open(os.path.join(w, 'FAILED'), 'w'))
                    with open(os.path.join(RAW, 'runs_c%d.jsonl' % SIZE), 'a') as f:
                        f.write(json.dumps({'id': cid, 'arm': arm, 'failed': True, 'attempts': attempts}) + '\n')
                    log('%s %s FAILED twice' % (cid, arm))
                    continue
            ps = json.load(open(psj))
            if not os.path.exists(yj):
                y = do_yield(cid, arm, w, ps['poly'])
                if y.get('error') or not y.get('unique'):
                    log('%s %s yield problem: %s' % (cid, arm, y))
                    continue
                json.dump(y, open(yj, 'w'))
            y = json.load(open(yj))
            rec = {'id': cid, 'arm': arm, 'budget_arm': BUDGET[arm], **{k: v for k, v in ps.items() if k not in ('machine_start',)},
                   'load_start': ps['machine_start']['loadavg'], 'ps_start': ps['machine_start']['top_ps'], 'yield': y}
            with open(os.path.join(RAW, 'runs_c%d.jsonl' % SIZE), 'a') as f:
                f.write(json.dumps(rec) + '\n')
            log('%s %s B=%s: wall %.1f (stage1 %.1f, ropt %.1f), files %d, ropt %s, E %.4g, unique %d, wall_bench %s, load1 %.2f' % (
                cid, arm, ps['budget_effective'], ps['wall_polyselect'], ps['wall_stage1'], ps['wall_ropt'], ps['n_stage1_files'],
                ps.get('n_ropt_done'), ps['E'], y['unique'], y['wall_bench'], ps['machine_start']['loadavg'][0]))
        except Exception:
            log('%s %s ERROR %s' % (cid, arm, traceback.format_exc()[-500:]))
            return
    n = len(done_keys())
    log('all %d runs recorded' % n)
    if n == len(items):
        open(os.path.join(RAW, 'READY_c%d' % SIZE), 'w').write('ok\n')


main()
