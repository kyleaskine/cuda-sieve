#!/usr/bin/env python3
"""Resumable T0 campaign.  usage: campaign.py SIZE [--tmax SECS] [--only ID] [--no-yield]
Per composite: search (driver) -> ropt (top M + 20 random) -> yield (15 top by E + 5 random).  Skips finished work.
Stops starting new work after --tmax seconds (a tool call lasts at most 10 minutes).  Run from the shell wrapped in
`bash -c 'ulimit -v 8388608; exec timeout N nice -n 19 python3 ...'`; the yield step takes the GPU lock itself (flock -o)."""
import argparse, json, os, subprocess, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t0lib
from t0lib import wdir, jload, jsave


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(t0lib.RAW, 'campaign.log'), 'a') as f:
        f.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('size', type=int); ap.add_argument('--tmax', type=float, default=480)
    ap.add_argument('--only'); ap.add_argument('--no-yield', action='store_true')
    a = ap.parse_args()
    T0 = time.time()
    left = lambda: a.tmax - (time.time() - T0)
    comps = [c for c in t0lib.composites(a.size) if not a.only or c['id'] == a.only]
    for c in comps:
        w = wdir(c['id'])
        if os.path.exists(os.path.join(w, 'FAILED')):
            continue
        if os.path.exists(os.path.join(w, 'yield_done')):
            continue
        if left() < 60:
            break
        try:
            if not os.path.exists(os.path.join(w, 'search.json')):
                if left() < 150:
                    break
                pr = subprocess.run(t0lib.cpu([sys.executable, os.path.join(t0lib.HERE, 'run_search.py'), c['id']], 400),
                                    capture_output=True, text=True)
                if pr.returncode != 0 or not os.path.exists(os.path.join(w, 'search.json')):
                    raise RuntimeError('search failed rc %s: %s' % (pr.returncode, (pr.stdout + pr.stderr)[-500:]))
                r = jload(os.path.join(w, 'search.json'))
                log('%s search: pool %d, sopt %.1fs, driver ropt %.1fs, driver E %s' % (
                    c['id'], r['n_sizeopt_pool'], r['wall_stage1_sopt'], r['wall_driver_ropt'], r['driver_E_ropt']))
            if not os.path.exists(os.path.join(w, 'ropt.json')):
                if left() < 200:
                    break
                r = t0lib.phase_ropt(c)
                log('%s ropt: %d/%d ok, wall %.1fs (phase %.1fs), best E %s' % (
                    c['id'], r['n_ropt_ok'], r['n_ropt_requested'], r['wall_ropt_extended'], r['wall_phase_total'], r['best_E']))
            ro = jload(os.path.join(w, 'ropt.json'))
            if ro['n_ropt_ok'] < t0lib.N_TOP + t0lib.N_RAND:
                open(os.path.join(w, 'FAILED'), 'w').write('only %d usable candidates\n' % ro['n_ropt_ok'])
                log('%s FAILED: %d usable candidates' % (c['id'], ro['n_ropt_ok']))
                continue
            if a.no_yield:
                continue
            items = t0lib.yield_items(c)
            stop = False
            for (i, kind, rep) in items:
                if os.path.exists(os.path.join(w, 'y', 'p%04d_r%d.json' % (i, rep))):
                    continue
                if left() < 75:
                    stop = True
                    break
                r = t0lib.run_yield(c, i, kind, rep)
                log('%s yield p%d %s rep%d: unique %s wall_bench %s s/urel %s rc %s' % (
                    c['id'], i, kind, rep, r.get('unique'), r.get('wall_bench'),
                    '%.3e' % r['sec_per_urel'] if r.get('sec_per_urel') else None, r.get('rc_bench', r.get('error'))))
            if stop:
                break
            open(os.path.join(w, 'yield_done'), 'w').write('ok\n')
            log('%s complete' % c['id'])
        except Exception:
            log('%s ERROR %s' % (c['id'], traceback.format_exc()[-600:]))
            open(os.path.join(w, 'FAILED'), 'w').write(traceback.format_exc())
    fails = sum(os.path.exists(os.path.join(wdir(c['id']), 'FAILED')) for c in t0lib.composites(a.size))
    done = sum(os.path.exists(os.path.join(wdir(c['id']), 'yield_done')) for c in t0lib.composites(a.size))
    log('size c%d: %d done, %d failed of %d (abort size if > 4 fail)' % (a.size, done, fails, len(t0lib.composites(a.size))))

main()
