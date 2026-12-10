#!/usr/bin/env python3
"""msieve polynomial-selection engines with a HARD wall-clock budget, for the comparison with CADO.

  ms-cpu     8 x `msieve -np` (stage 1 + size-opt + root-opt inline, one thread each) on disjoint
             leading-coefficient blocks; SIGINT to all at the budget.
  ms-gpu     GPU `-np1` (stage 1) until 45% of the budget (SIGINT; 55% in the first c100-c135 runs), 8 x `-nps` on slices of the hit file until
             85% (80%), then 8 x `-npr` over the .ms entries best-first (sorted by exp(alpha)*norm) until the budget.
  hyb-a      as ms-gpu up to the .ms file, then CADO polyselect_ropt (gpunfs batches of 4 x threads) on the
             best nrkeep entries, until the budget.
  hyb-b      CADO pool (a finished cado_run.py workdir): its best nrkeep size-optimised candidates ->
             8 x msieve -npr, until the budget.
  pool-ropt  both root optimisers on one candidate pool (no budget), timed.

Every run: fresh savefiles, `poly_deadline` NOT relied on (the external SIGINT is the budget).
Writes OUT/result.json and OUT/best.poly (best by msieve's own score) / OUT/best_common.poly (by the common evaluator).
usage: ms_engine.py ENGINE NAME OUTDIR BUDGET_SECS [--window J] [--stage1-norm X] [--nrkeep K] [--cado-dir D]
"""
import argparse, glob, json, os, re, shutil, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psel
gpunfs = psel.gpunfs

T = 8
# ad step (spacing of msieve's leading coefficients) and coefficients per CPU process block at the 1x budget
AD_STEP = {100: 420, 110: 12, 120: 12, 135: 60, 150: 60}


def popen(cmd, cwd, out, gpu=False):
    if gpu:
        cmd = ['flock', '-o', psel.LOCK] + cmd
    return subprocess.Popen(cmd, cwd=cwd, stdout=open(out, 'w'), stderr=subprocess.STDOUT, start_new_session=True)


def stop_all(procs, deadline, grace=20):
    """wait for the procs until `deadline` (monotonic), SIGINT the process groups, SIGKILL after grace.
    Returns (time the last proc ended, whether SIGINT was needed)."""
    intr = False
    while time.monotonic() < deadline and any(p.poll() is None for p in procs):
        time.sleep(0.05)
    for p in procs:
        if p.poll() is None:
            intr = True
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    g = time.monotonic() + grace
    while time.monotonic() < g and any(p.poll() is None for p in procs):
        time.sleep(0.05)
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    return time.monotonic(), intr


def count(path):
    try:
        return sum(1 for _ in open(path, errors='replace'))
    except OSError:
        return 0


def msieve_args(base, **kw):
    return ' '.join([base] + ['%s=%s' % kv for kv in kw.items() if kv[1] is not None])


class Run:
    def __init__(self, a):
        self.a = a
        self.n = psel.number(a.name)
        self.d = gpunfs.ndigits(self.n)
        self.out = os.path.abspath(a.outdir)
        os.makedirs(self.out, exist_ok=True)
        self.rec = {'engine': a.engine, 'name': a.name, 'budget': a.budget, 'window': a.window}
        self.t0 = time.monotonic()
        self.dl = self.t0 + a.budget

    def el(self):
        return time.monotonic() - self.t0

    # -- msieve phases ------------------------------------------------------
    def ms_cpu(self):
        a = self.a
        step = AD_STEP.get(self.d, 60)
        k = max(2, int(a.cpu_coeffs))
        blk = step * k
        lo = 1 + a.window * T * blk
        procs = []
        for i in range(T):
            w = os.path.join(self.out, 'c%d' % i); os.makedirs(w, exist_ok=True)
            for f in glob.glob(w + '/*'):
                os.remove(f)
            args = msieve_args('', min_coeff=lo + i * blk, max_coeff=lo + (i + 1) * blk - 1,
                               stage1_norm=a.stage1_norm, stage2_norm=a.stage2_norm, polydegree=a.degree, min_evalue=a.min_evalue,
                               poly_deadline=0).strip()
            procs.append(popen([psel.MSIEVE, '-np', args, '-t', '1', '-v', '-s', 'x.dat', '-l', 'x.log', '-nf', 'x.fb',
                                str(self.n)], w, w + '/out'))
        end, intr = stop_all(procs, self.dl)
        self.rec.update(stage1_wall=end - self.t0, sigint=intr, coeff_block=blk, ad_lo=lo)
        self.collect_p([os.path.join(self.out, 'c%d' % i, 'x.dat.p') for i in range(T)])
        self.rec['hits'] = None

    def gpu_stage1(self, frac):
        a = self.a
        w = os.path.join(self.out, 'g')
        shutil.rmtree(w, ignore_errors=True); os.makedirs(w)
        args = msieve_args('', min_coeff=a.min_coeff, max_coeff=a.max_coeff, stage1_norm=a.stage1_norm, stage2_norm=a.stage2_norm, polydegree=a.degree, poly_deadline=0).strip()
        p = popen([psel.MSIEVE_CUDA, '-np1', args, '-t', '8', '-v', '-s', 'x.dat', '-l', 'x.log', '-nf', 'x.fb', str(self.n)],
                  w, w + '/out', gpu=True)
        end, intr = stop_all([p], self.t0 + frac * a.budget)
        self.rec.update(stage1_wall=end - self.t0, stage1_sigint=intr, hits=count(w + '/x.dat.m'))
        # after SIGINT the main thread still walks (and prints) the remaining coefficients with the work skipped,
        # so the 'coeff' lines overstate progress: the largest leading coefficient among the hits is the honest measure
        co = []
        for l in open(w + '/x.dat.m', errors='replace'):
            t = l.split(None, 1)
            if t and t[0].isdigit():
                co.append(int(t[0]))
        self.rec['ad_last'] = max(co) if co else None
        return w

    def nps(self, w, frac):
        n_hits = self.rec['hits']
        procs = []
        lines = open(w + '/x.dat.m').read().splitlines()
        for i in range(T):
            d = os.path.join(w, 's%d' % i); os.makedirs(d, exist_ok=True)
            for f in glob.glob(d + '/*'):
                os.remove(f)
            open(d + '/x.dat.m', 'w').write('\n'.join(lines[i::T]) + '\n')
            procs.append(popen([psel.MSIEVE, '-nps', msieve_args('', stage1_norm=self.a.stage1_norm, stage2_norm=self.a.stage2_norm, polydegree=self.a.degree).strip(),
                                '-t', '1', '-v', '-s', 'x.dat', '-l', 'x.log', '-nf', 'x.fb', str(self.n)], d, d + '/out'))
        end, intr = stop_all(procs, self.t0 + frac * self.a.budget)
        ms = []
        for i in range(T):
            ms += psel.read_ms(os.path.join(w, 's%d' % i, 'x.dat.ms'))
        ms.sort(key=lambda t: t[2])
        self.rec.update(nps_end=end - self.t0, nps_sigint=intr, ms_entries=len(ms))
        return ms

    def npr(self, ms, w):
        procs = []
        for i in range(T):
            d = os.path.join(w, 'r%d' % i); os.makedirs(d, exist_ok=True)
            for f in glob.glob(d + '/*'):
                os.remove(f)
            with open(d + '/x.dat.ms', 'w') as f:
                for p, al, nm in ms[i::T]:
                    dd = gpunfs.poly_degree(p)
                    f.write(' '.join(p['c%d' % j] for j in range(dd, -1, -1)) + ' %s %s %g %g\n' % (p['Y1'], p['Y0'], al, nm))
            procs.append(popen([psel.MSIEVE, '-npr', msieve_args('', stage1_norm=self.a.stage1_norm, stage2_norm=self.a.stage2_norm, polydegree=self.a.degree,
                                                                  min_evalue=self.a.min_evalue).strip(),
                                '-t', '1', '-v', '-s', 'x.dat', '-l', 'x.log', '-nf', 'x.fb', str(self.n)], d, d + '/out'))
        t1 = time.monotonic()
        end, intr = stop_all(procs, self.dl)
        self.rec.update(npr_wall=end - t1, npr_sigint=intr)
        self.collect_p([os.path.join(w, 'r%d' % i, 'x.dat.p') for i in range(T)])

    def ropt_cado(self, ms, k):
        """CADO polyselect_ropt on the best k .ms entries (gpunfs batch rule), until the budget."""
        cp = gpunfs.cado_params(self.d)
        eff = float(cp.get('ropteffort', 5.0))
        area, bf, bg = psel.eval_params(self.d)
        cands = []
        for p, al, nm in ms[:k]:
            q = dict(p); q['n'] = str(self.n)
            cands.append((nm, q))
        w = os.path.join(self.out, 'ropt'); os.makedirs(w, exist_ok=True)
        best, done, batch = None, 0, max(4, 4 * T)
        res = []
        t1 = time.monotonic()
        for i in range(0, len(cands), batch):
            if res and time.monotonic() > self.dl:
                break
            inp, outp = '%s/in.%d' % (w, i), '%s/out.%d' % (w, i)
            gpunfs.write_ropt_input(cands[i:i + batch], inp)
            pr = popen([os.path.join(gpunfs.CADO_DIR, 'build', 'local', 'polyselect', 'polyselect_ropt'), '-t', str(T), '-inputpolys',
                        inp, '-ropteffort', '%g' % eff, '-area', '%.1f' % area, '-Bf', '%.1f' % bf, '-Bg', '%.1f' % bg], w, outp)
            stop_all([pr], self.dl + 60, grace=5)  # a started batch is allowed to finish (driver rule); +60 s cap
            res += gpunfs.parse_ropt_output(outp)
            done = min(len(cands), i + batch)
        self.rec.update(ropt_wall=time.monotonic() - t1, ropt_cands=done, ropt_eff=eff)
        out = []
        for e, p in res:
            out.append((e, p))
        self.cado_ropt = out

    def collect_p(self, files):
        allp = []
        for f in files:
            allp += psel.read_msieve_p(f) if os.path.exists(f) else []
        self.msp = allp
        self.rec['p_blocks'] = len(allp)

    # -- result ---------------------------------------------------------------
    def finish(self, cado=False):
        rec = self.rec
        rec['wall'] = self.el()
        rec['overrun'] = rec['wall'] - self.a.budget
        rec['degree'] = None
        best = None
        if cado:
            cands = [(e, p, 'cado') for e, p in self.cado_ropt]
        else:
            cands = [(e, p, 'msieve') for e, p in self.msp]
        if not cands:
            rec['E_pick'] = rec['E_best_common'] = None
            json.dump(rec, open(self.out + '/result.json', 'w'), indent=1)
            print(json.dumps(rec))
            return
        # the engine's own pick: msieve -> its e; CADO ropt -> its MurphyE
        cands.sort(key=lambda t: -t[0])
        pick = cands[0]
        rec['own_score_pick'] = pick[0]
        ev = []
        for e, p, src in cands[:60]:
            q = dict(p)
            E, sk = psel.murphy(q, self.n, self.d)
            if E:
                q['skew'] = sk
                ev.append((E, q))
        ev.sort(key=lambda t: -t[0])
        pe, _ = psel.murphy(pick[1], self.n, self.d)
        rec['E_pick'] = pe
        rec['E_best_common'] = ev[0][0] if ev else None
        rec['degree'] = gpunfs.poly_degree(pick[1])
        for name, q in (('best.poly', pick[1]), ('best_common.poly', ev[0][1])):
            open(os.path.join(self.out, name), 'w').write('# E_common %s\n' % (pe if name == 'best.poly' else ev[0][0]) + psel.poly_text(q, self.n))
        json.dump(rec, open(self.out + '/result.json', 'w'), indent=1)
        print(json.dumps(rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('engine'); ap.add_argument('name'); ap.add_argument('outdir'); ap.add_argument('budget', type=float)
    ap.add_argument('--window', type=int, default=0)
    ap.add_argument('--stage1-norm'); ap.add_argument('--stage2-norm'); ap.add_argument('--min-evalue'); ap.add_argument('--degree')
    ap.add_argument('--min-coeff', default=None); ap.add_argument('--max-coeff', default=None)
    ap.add_argument('--nrkeep', type=int, default=30)
    ap.add_argument('--cpu-coeffs', type=int, default=4, help='leading coefficients per CPU process block')
    ap.add_argument('--cado-dir'); ap.add_argument('--reuse', help='hyb-a: take stage 1 + nps of this finished ms-gpu run')
    ap.add_argument('--s1-frac', type=float, default=0.45); ap.add_argument('--nps-frac', type=float, default=0.85)
    a = ap.parse_args()
    r = Run(a)
    if a.engine == 'ms-cpu':
        r.ms_cpu(); r.finish()
    elif a.engine in ('ms-gpu', 'hyb-a'):
        if a.window and not a.min_coeff:
            sys.exit('--window for GPU runs needs --min-coeff')
        if a.reuse:
            prev = json.load(open(os.path.join(a.reuse, 'result.json')))
            w = os.path.join(a.reuse, 'g')
            ms = []
            for i in range(T):
                ms += psel.read_ms(os.path.join(w, 's%d' % i, 'x.dat.ms'))
            ms.sort(key=lambda t: t[2])
            for k in ('stage1_wall', 'hits', 'ad_last', 'nps_end', 'ms_entries'):
                r.rec[k] = prev.get(k)
            r.rec['reused'] = a.reuse
            r.t0 = time.monotonic() - prev['nps_end']; r.dl = r.t0 + a.budget
        else:
            w = r.gpu_stage1(a.s1_frac)
            ms = r.nps(w, a.nps_frac)
        r.rec['ms_best_norm'] = ms[0][2] if ms else None
        if a.engine == 'ms-gpu':
            r.npr(ms, w); r.finish()
        else:
            r.ropt_cado(ms, a.nrkeep); r.finish(cado=True)
    elif a.engine == 'hyb-b':
        files = sorted(f for f in glob.glob(os.path.join(a.cado_dir, 'cado', '*.upload', '*.polyselect1.*'))
                       if re.search(r'\.polyselect1\.\d+-\d+$', f))
        cands = gpunfs.best_sizeopt(files, a.nrkeep)
        ms = []
        for e, p in cands:
            ms.append((p, 0.0, e))
        w = os.path.join(r.out, 'h'); os.makedirs(w, exist_ok=True)
        r.rec['cado_pool'] = len(cands)
        if cands:
            a.degree = str(gpunfs.poly_degree(cands[0][1]))
        if r.d < 101 and a.degree == '5' and not a.stage2_norm:
            a.stage2_norm, a.stage1_norm = '4e12', '9.89e15'    # msieve's degree-5 table starts at 100.0 digits; c100 is 99.2
        a.min_evalue = a.min_evalue or '1e-30'                  # no weeding: every candidate gets the full root optimisation
        r.npr(ms, w); r.finish()
    else:
        sys.exit('unknown engine')


if __name__ == '__main__':
    main()
