#!/usr/bin/env python3
"""T2b confirmation stage: full driver, default budget vs --polyselect-budget 12 (winning arm A12), on T2bf110_00..07, order per composite
random.Random('T2b-conf-order-'+id).  Resumable: results appended to raw/conf.jsonl.  usage: confirm.py [--tmax SECS]
The driver takes the GPU lock itself (--gpu-lock, as flock -o around each GPU command); the process is under nice -n 19 and timeout 900, not under ulimit (CUDA)."""
import argparse, json, os, random, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
REPO = '/home/harryw/cuda-sieve-experimental'
LOCK = '/tmp/claude-1000/s/105651047671/scratchpad/gpu.lock'
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/T0_data/scripts')
import t0lib
WIN = 12.0


def done():
    p = os.path.join(RAW, 'conf.jsonl')
    return {(json.loads(l)['id'], json.loads(l)['arm']) for l in open(p)} if os.path.exists(p) else set()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tmax', type=float, default=300)
    a = ap.parse_args()
    t00 = time.time()
    items = []
    for i in range(8):
        cid = 'T2bf110_%02d' % i
        arms = ['default', 'B12']
        random.Random('T2b-conf-order-' + cid).shuffle(arms)
        items += [(cid, x) for x in arms]
    for cid, arm in items:
        if (cid, arm) in done():
            continue
        if a.tmax - (time.time() - t00) < 330:
            print('time slice used up'); return
        c = t0lib.get(cid)
        w = os.path.join(RAW, 'work_conf_%s_%s' % (cid, arm))
        shutil.rmtree(w, ignore_errors=True)
        os.makedirs(w)
        cmd = ['nice', '-n', '19', 'timeout', '900', sys.executable, os.path.join(REPO, 'gpunfs.py'), str(c['N']), '-t', '8', '--gpu-lock', LOCK, '--workdir', os.path.join(w, 'job')]
        if arm == 'B12':
            cmd += ['--polyselect-budget', '%g' % WIN]
        t0 = time.monotonic()
        with open(os.path.join(w, 'driver.log'), 'w') as f:
            pr = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
        wall = time.monotonic() - t0
        txt = open(os.path.join(w, 'driver.log'), errors='replace').read()
        m = re.search(r'FACTORED: (\d+) \* (\d+)', txt)
        fac = sorted(int(x) for x in m.groups()) if m else None
        rec = {'id': cid, 'arm': arm, 'rc': pr.returncode, 'wall_outer': wall, 'factored': fac is not None, 'factors_match': fac == sorted([c['p'], c['q']]) if fac else False,
               'cmd_tail': cmd[-2:], 'loadavg_end': os.getloadavg()[0]}
        for key, pat in (('total_driver', r'total\s+([0-9.]+) s\s+\(wall clock'), ('polyselect_line', r'(polyselect: [^\n]*)'),
                         ('polysel_stage', r'polyselect\s+([0-9.]+) s'), ('sieve', r'sieve\s+([0-9.]+) s'), ('filter', r'filter\s+([0-9.]+) s'),
                         ('linalg', r'linalg\s+([0-9.]+) s'), ('sqrt', r'sqrt\s+([0-9.]+) s')):
            mm = re.search(pat, txt)
            if mm:
                rec[key] = mm.group(1)
        for key, pat in (('poly_E', r'Murphy E ([0-9.e+-]+) \(CADO normalisation\)'),):
            mm = re.search(pat, txt)
            if mm:
                rec[key] = mm.group(1)
        rec['verify_lines'] = [l.strip()[:160] for l in txt.splitlines() if re.search(r'verif|checker|bad relation', l, re.I)][:8]
        with open(os.path.join(RAW, 'conf.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps({k: rec[k] for k in ('id', 'arm', 'rc', 'wall_outer', 'factored', 'factors_match', 'total_driver', 'polysel_stage')}), flush=True)
        # large work files are removed by the driver's cleanup after a verified factorisation; keep log only
        shutil.rmtree(os.path.join(w, 'job'), ignore_errors=True) if rec['factored'] else None
    if len(done()) == len(items):
        open(os.path.join(RAW, 'conf.READY'), 'w').write('ok\n')
        print('conf READY')


main()
