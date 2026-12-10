#!/usr/bin/env python3
"""Real sieve yield of a polynomial: bench --pipeline --cofactor on the driver's parameter row over a fixed
special-q band (gpunfs.select_row(d), the q band starts at the row's qmin), then count unique (a,b).
usage: yield.py NAME POLYFILE OUTDIR [--qwidth W] [--tag T]
Prints one tab-separated line: tag name E wall_s raw unique q_width urel_per_q sec_per_urel
(the bench wall includes ~2 s start-up and the factor-base build, identical for every polynomial of a
size; sec_per_urel is therefore total wall / unique, and the table compares polynomials at one band)."""
import argparse, os, re, subprocess, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psel
gpunfs = psel.gpunfs

DEFAULT_WIDTH = {100: 180000, 110: 100000, 120: 100000, 135: 160000, 150: 300000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('poly'); ap.add_argument('outdir')
    ap.add_argument('--qwidth', type=int); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    n = psel.number(a.name); d = gpunfs.ndigits(n)
    poly, murphy = gpunfs.parse_poly_file(a.poly)
    poly['n'] = str(n)
    err = gpunfs.check_poly(poly, n)
    if err:
        sys.exit('bad polynomial: ' + err)
    e, sk = psel.murphy(poly, n, d)
    os.makedirs(a.outdir, exist_ok=True)
    args = gpunfs.build_parser().parse_args([str(n), '--workdir', a.outdir])
    tools = gpunfs.Tools(args)
    run = gpunfs.NFSRun(n, a.outdir, args, tools)
    p = gpunfs.select_row(d)
    run.state.d['poly'] = poly; run.state.d['murphy'] = e; run.state.d['poly_source'] = a.tag
    run.write_job(p)
    w = a.qwidth or DEFAULT_WIDTH.get(p['d'], 60000)
    qa, qb = p['qmin'], p['qmin'] + w - 1
    chunk = os.path.join(a.outdir, 'yield.rels')
    for f in (chunk, chunk + '.part', chunk + '.runlog'):
        if os.path.exists(f):
            os.remove(f)
    fbc = os.path.join(a.outdir, 'alg.roots1')
    if os.path.exists(fbc):
        os.remove(fbc)      # the factor base belongs to ONE polynomial; a stale one gives 0 relations
    cmd = run.bench_cmd(p, qa, qb, chunk)
    pre = ['flock', '-o', psel.LOCK]
    if not os.path.exists(fbc) and os.access(tools.fbgen_gpu, os.X_OK):
        subprocess.run(pre + [tools.fbgen_gpu, '--poly', os.path.join(a.outdir, 'nfs.job'), '--alim', str(p['alim']),
                              '--maxbits', str(p['logI']), '--out', fbc], capture_output=True)
        cmd = run.bench_cmd(p, qa, qb, chunk)
    t0 = time.monotonic()
    r = subprocess.run(pre + cmd, capture_output=True, text=True)
    wall = time.monotonic() - t0
    open(os.path.join(a.outdir, 'bench.out'), 'w').write(r.stdout + r.stderr)
    raw, seen = 0, set()
    for line in open(chunk):
        raw += 1
        seen.add(line.split(':', 1)[0])
    u = len(seen)
    print('\t'.join(str(x) for x in (a.tag, a.name, '%.4g' % e, '%.1f' % wall, raw, u, w, '%.3f' % (u / w),
                                     '%.3e' % (wall / max(u, 1)), 'rc%d' % r.returncode)))


if __name__ == '__main__':
    main()
