#!/usr/bin/env python3
"""T2c confirmation stage (adapted from T2b confirm.py), resumable in SESSIONS.
usage: confirm.py SIZE BUDGET [--tmax SECS]      e.g.  confirm.py 100 9.0     (one tool call, <= 10 min)
Full driver on T2cf<SIZE>_00..05: arm 'default' (no budget flag) and arm 'B' (--polyselect-budget BUDGET), per-composite order
random.Random('T2c-conf-order-' + id).  A driver run that does not finish inside the call is cut by `timeout -k 30` (SIGTERM, the driver saves
its state and exits 130) and resumed with the identical command in the next call (the driver's own documented resume);
wall = sum of the outer walls of all sessions.  State in raw/conf_c<SIZE>_state.json, finished runs appended to raw/conf_c<SIZE>.jsonl.
The driver is run through scripts/gpunfs_signfix.py (unmodified gpunfs.py + sign normalisation of msieve.fb, see notes.md).  The driver takes the GPU lock itself (--gpu-lock, as flock -o around each GPU command); nice -n 19, no ulimit (CUDA)."""
import argparse, json, os, random, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), 'raw')
REPO = '/home/harryw/cuda-sieve-experimental'
LOCK = '/tmp/claude-1000/s/105651047671/scratchpad/gpu.lock'
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/T0_data/scripts')
import t0lib
CUT = (124, 130, 137, 143)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', type=int); ap.add_argument('budget', type=float)
    ap.add_argument('--tmax', type=float, default=570)
    a = ap.parse_args()
    S = a.size
    stf = os.path.join(RAW, 'conf_c%d_state.json' % S)
    outf = os.path.join(RAW, 'conf_c%d.jsonl' % S)
    state = json.load(open(stf)) if os.path.exists(stf) else {}
    t00 = time.time()
    items = []
    for i in range(6):
        cid = 'T2cf%d_%02d' % (S, i)
        arms = ['default', 'B']
        random.Random('T2c-conf-order-' + cid).shuffle(arms)
        items += [(cid, x) for x in arms]
    for cid, arm in items:
        key = '%s|%s' % (cid, arm)
        st = state.setdefault(key, {'segments': [], 'done': False})
        if st['done']:
            continue
        left = a.tmax - (time.time() - t00)
        if left < (240 if S == 100 and not st['segments'] else 90):
            print('time slice used up'); break
        c = t0lib.get(cid)
        w = os.path.join(RAW, 'work_conf_c%d_%s_%s' % (S, cid, arm))
        if not st['segments']:
            shutil.rmtree(w, ignore_errors=True)
            os.makedirs(w)
        cmd = ['nice', '-n', '19', sys.executable, os.path.join(HERE, 'gpunfs_signfix.py'), str(c['N']), '-t', '8', '--gpu-lock', LOCK, '--workdir', os.path.join(w, 'job')]
        if arm == 'B':
            cmd += ['--polyselect-budget', '%g' % a.budget]
        seg_to = int(left - 45)
        tcmd = ['timeout', '-k', '30', str(seg_to)] + cmd
        t0 = time.monotonic()
        with open(os.path.join(w, 'driver.log'), 'a') as f:
            f.write('\n##### session %d start %s (timeout %d s)\n' % (len(st['segments']) + 1, time.strftime('%F %T'), seg_to))
            f.flush()
            pr = subprocess.run(tcmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
        wall = time.monotonic() - t0
        st['segments'].append({'wall': wall, 'rc': pr.returncode, 'loadavg_end': os.getloadavg()[0]})
        print(json.dumps({'id': cid, 'arm': arm, 'session': len(st['segments']), 'rc': pr.returncode, 'wall': round(wall, 1)}), flush=True)
        if pr.returncode in CUT:
            json.dump(state, open(stf, 'w'))
            continue
        st['done'] = True
        txt = open(os.path.join(w, 'driver.log'), errors='replace').read()
        m = re.search(r'FACTORED: (\d+) \* (\d+)', txt)
        fac = sorted(int(x) for x in m.groups()) if m else None
        blk = txt[txt.rfind('stage times'):]
        stages = {k: float(mm.group(1)) for k in ('polyselect', 'sieve', 'filter', 'linalg', 'sqrt') for mm in [re.search(r'\n\S*\s+%s\s+([0-9.]+) s' % k, blk)] if mm}
        rec = {'id': cid, 'arm': arm, 'budget_flag': a.budget if arm == 'B' else None, 'rc': pr.returncode, 'sessions': len(st['segments']),
               'wall_sum': sum(s['wall'] for s in st['segments']), 'segments': st['segments'], 'factored': fac is not None,
               'factors_match': fac == sorted([c['p'], c['q']]) if fac else False, 'stages': stages}
        mm = re.search(r'Murphy E ([0-9.e+-]+) \(CADO normalisation\)', txt)
        rec['poly_E'] = mm.group(1) if mm else None
        mm = re.findall(r'polyselect: ([^\n]*)', txt)
        rec['polyselect_line'] = mm[-1] if mm else None
        rec['signfix_used'] = 'signfix:' in txt
        try:
            pl = open(os.path.join(w, 'job', 'nfs.poly')).read()
            rec['lead_negative'] = bool(re.search(r'^c5: -', pl, re.M)) if re.search(r'^c5:', pl, re.M) else None
        except OSError:
            rec['lead_negative'] = None
        rec['verify_lines'] = [l.strip()[:160] for l in txt.splitlines() if re.search(r'verif|checker|bad relation', l, re.I)][:8]
        with open(outf, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        json.dump(state, open(stf, 'w'))
        print(json.dumps({k: rec[k] for k in ('id', 'arm', 'rc', 'sessions', 'wall_sum', 'factored', 'factors_match', 'stages')}), flush=True)
        shutil.rmtree(os.path.join(w, 'job'), ignore_errors=True) if rec['factored'] else None
    json.dump(state, open(stf, 'w'))
    if all(state.get('%s|%s' % (cid, arm), {}).get('done') for cid, arm in items):
        open(os.path.join(RAW, 'conf_c%d.READY' % S), 'w').write('ok\n')
        print('conf READY')


main()
