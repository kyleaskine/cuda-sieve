#!/usr/bin/env python3
"""CADO engine of the comparison: gpunfs.py's own polynomial-selection stage (b) in isolation.
usage: cado_run.py DIGITS_NAME WORKDIR [--mult M | --budget S] [-t 8]
Budget = M x the driver's 12% rule (polyselect_budget) unless --budget is given.
Prints 'POLYONLY ... wall S E x' like bench/nfsdriver_tests/c135_polyselect.txt.  The CADO workdir
(<WORKDIR>/cado, with the size-optimised candidates in *.upload/) is kept for the hybrid runs."""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
import gpunfs  # noqa: E402


def number(name):
    if name == 'c110':
        for l in open(os.path.join(REPO, 'oracle', 'c110.job')):
            if l.startswith('n:'):
                return int(l.split()[1])
    for l in open(os.path.join(REPO, 'bench', 'nfsdriver_tests', 'numbers.tsv')):
        f = l.rstrip('\n').split('\t')
        if f[0] == name:
            return int(f[2])
    raise SystemExit('unknown number ' + name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('workdir')
    ap.add_argument('--mult', type=float, default=1.0)
    ap.add_argument('--budget', type=float)
    ap.add_argument('-t', type=int, default=8)
    ap.add_argument('--window', type=int, default=0, help='shift the ad range by window x (nvals x incr): a disjoint search window')
    a = ap.parse_args()
    n = number(a.name)
    args = gpunfs.build_parser().parse_args([str(n), '-t', str(a.t), '--workdir', a.workdir])
    tools = gpunfs.Tools(args)
    d = gpunfs.ndigits(n)
    b, why = gpunfs.polyselect_budget(d, a.t, tools.have_cuda_la(), args.oversieve, None, None)
    args.polyselect_budget = a.budget if a.budget else b * a.mult
    os.makedirs(a.workdir, exist_ok=True)
    plans = []
    orig = gpunfs.cado_plan

    def plan(*x, **k):
        r = orig(*x, **k)
        sh = a.window * r['nvals'] * r['incr']
        r['admin'] += sh; r['admax'] += sh
        plans.append(dict(r))
        return r
    gpunfs.cado_plan = plan
    run = gpunfs.NFSRun(n, a.workdir, args, tools)
    t0 = time.monotonic()
    run.polyselect()
    wall = time.monotonic() - t0
    print('POLYONLY d=%d wall %.1f s E %.4g budget %.1f' % (d, wall, run.state.d['murphy'], args.polyselect_budget))
    import json
    json.dump({'name': a.name, 'window': a.window, 'mult': a.mult, 'budget': args.polyselect_budget, 'wall': wall,
               'E': run.state.d['murphy'], 'nrkeep': plans[-1]['nrkeep'] if plans else None,
               'admin': plans[-1]['admin'] if plans else None, 'admax': plans[-1]['admax'] if plans else None,
               'stop': run.state.d.get('poly_budget', {}).get('stop')}, open(os.path.join(a.workdir, 'result.json'), 'w'))


if __name__ == '__main__':
    main()
