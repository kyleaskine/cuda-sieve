#!/usr/bin/env python3
"""T2c (copy of T2b polysel_one.py, plus ropt_killed/ropt_note/plan fields): one run of the driver's own polynomial selection (gpunfs.NFSRun.polyselect(), unchanged) at a budget override,
exactly as T0's run_search.py does it but with args --polyselect-budget B.  usage: polysel_one.py CID BUDGET WORKDIR OUT.json
Hooks (observation only): gpunfs.best_sizeopt (end of stage 1, stage-1 file list and mtimes) and gpunfs.emit (driver messages).
CPU only; the caller wraps it in `bash -c 'ulimit -v 8388608; exec timeout N nice -n 19 python3 ...'`."""
import glob, json, os, shutil, subprocess, sys, time
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/T0_data/scripts')
import t0lib
psel, gpunfs = t0lib.psel, t0lib.gpunfs


def machine():
    la = open('/proc/loadavg').read().split()[:3]
    ps = subprocess.run(['ps', '-eo', 'pcpu,args', '--sort=-pcpu'], capture_output=True, text=True).stdout.splitlines()[1:5]
    return {'loadavg': [float(x) for x in la], 'top_ps': [s.strip()[:90] for s in ps]}


def main():
    cid, budget, w, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    c = t0lib.get(cid)
    n, d = c['N'], c['digits']
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    args = gpunfs.build_parser().parse_args([str(n), '-t', str(t0lib.THREADS), '--workdir', w, '--polyselect-budget', '%r' % budget])
    tools = gpunfs.Tools(args)
    run = gpunfs.NFSRun(n, w, args, tools)
    eff_budget, why = gpunfs.polyselect_budget(d, t0lib.THREADS, tools.have_cuda_la(), args.oversieve, None, args.polyselect_budget)
    marks, msgs = {}, []
    orig_best, orig_emit = gpunfs.best_sizeopt, gpunfs.emit

    def hook(files, k):
        marks.setdefault('t_sopt_end', time.monotonic())
        marks['k'] = k
        marks['files'] = sorted((os.path.getmtime(f) - marks['wall0'], os.path.basename(f)) for f in files if os.path.exists(f))
        return orig_best(files, k)

    def emit(msg=''):
        msgs.append((round(time.monotonic() - marks['t0'], 2), str(msg)))
        return orig_emit(msg)
    gpunfs.best_sizeopt, gpunfs.emit = hook, emit
    mach = machine()
    marks['wall0'] = time.time()
    t0 = marks['t0'] = time.monotonic()
    err = None
    try:
        run.polyselect()
    except Exception as e:      # StageError etc: recorded, not hidden
        err = repr(e)
    finally:
        gpunfs.best_sizeopt, gpunfs.emit = orig_best, orig_emit
    t1 = time.monotonic()
    st = run.state.d
    rec = {'id': cid, 'budget_requested': budget, 'budget_effective': st.get('poly_budget', {}).get('budget', eff_budget),
           'budget_text': why, 'wall_polyselect': t1 - t0, 'wall_stage1': marks.get('t_sopt_end', t1) - t0,
           'wall_ropt': t1 - marks.get('t_sopt_end', t1), 'error': err, 'machine_start': mach,
           'machine_end_load1': os.getloadavg()[0], 'poly': st.get('poly'), 'murphy_driver': st.get('murphy'),
           'poly_budget': st.get('poly_budget'), 'nrkeep': marks.get('k'),
           'stage1_files': marks.get('files'), 'n_stage1_files': len(marks.get('files') or []),
           'retry_half_budget': any('retrying once with half the budget' in m for _, m in msgs),
           'msgs': [(t, m) for t, m in msgs if any(s in m for s in ('budget:', 'CADO polyselect', 'time split', 'size-opt stopped', 'root-opt', 'polyselect used', 'polynomial:', 'retrying'))]}
    stop = (st.get('poly_budget') or {}).get('stop') or ''
    rec['ropt_killed'] = 'hard limit' in stop
    rec['ropt_tail_skipped'] = 'tail skipped' in stop
    rec['stop_text'] = stop
    try:
        pl = gpunfs.cado_plan(d, eff_budget, t0lib.THREADS, gpunfs.cado_params(d))
        rec['plan'] = {k: pl[k] for k in ('nvals', 'adrange', 'nrkeep', 'ropteffort')}
    except Exception as e:
        rec['plan'] = repr(e)
    for _, m in msgs:
        if m.startswith('root-opt: '):
            rec['n_ropt_done'] = int(m.split()[1])
        if m.startswith('size-opt stopped'):
            rec['sizeopt_msg'] = m
    cdir = os.path.join(w, 'cado')
    pool = t0lib.all_sizeopt(cdir) if os.path.isdir(cdir) else []
    rec['n_pool'] = len(pool)
    rec['best_size_expE'] = [round(i['exp_E'], 3) for _, i in pool[:12]]
    if st.get('poly'):
        e, sk = psel.murphy(st['poly'], n, d)
        rec['E'], rec['skew_common'] = e, sk
        with open(os.path.join(w, 'nfs.poly'), 'a'):
            pass
    shutil.rmtree(cdir, ignore_errors=True)     # work files are large; logs/ stays
    with open(out, 'w') as f:
        json.dump(rec, f)
    print(json.dumps({k: rec[k] for k in ('id', 'budget_requested', 'budget_effective', 'wall_polyselect', 'wall_stage1', 'wall_ropt',
                                          'n_stage1_files', 'nrkeep', 'n_ropt_done', 'n_pool', 'E', 'error', 'retry_half_budget') if k in rec}))
    return 0 if st.get('poly') else 3


sys.exit(main())
