#!/usr/bin/env python3
"""T0 data campaign: shared helpers.  Everything here calls the driver's own code (gpunfs.NFSRun.polyselect ->
_run_cado -> CADO stage 1 + size optimisation, polyselect_ropt) and bench/polysel/psel.py's evaluator.
No product file is edited; the only hook is a wrapper around gpunfs.best_sizeopt (to capture every candidate)."""
import glob, json, math, os, random, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(T0)))
sys.path.insert(0, os.path.join(REPO, 'bench', 'polysel'))
import psel  # noqa: E402  (also imports gpunfs from REPO)
gpunfs = psel.gpunfs

COMPOSITES = os.path.join(REPO, 'research', 'polysel', 'data', 'composites.tsv')
RAW = os.path.join(T0, 'raw')
THREADS = 8
ROPT_CAP = {100: 60, 110: 60, 120: 40}     # candidates root-optimised per composite (min needed: 30)
N_TOP, N_RAND = 15, 5


def composites(digits=None):
    out = []
    for l in open(COMPOSITES):
        if l.startswith('#') or not l.strip():
            continue
        f = l.rstrip('\n').split('\t')
        r = {'id': f[0], 'digits': int(f[1]), 'p': int(f[2]), 'q': int(f[3]), 'N': int(f[4]), 'seed': f[5]}
        if digits is None or r['digits'] == digits:
            out.append(r)
    return out


def get(cid):
    return next(r for r in composites() if r['id'] == cid)


def wdir(cid):
    return os.path.join(RAW, cid)


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def jsave(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def cpu(cmd, secs):
    """CPU-heavy command under the safety wrapper of the rules."""
    return ['bash', '-c', 'ulimit -v 8388608; exec timeout %d nice -n 19 %s' % (secs, ' '.join(cmd))]


# --- parsing all of CADO's size-optimised candidates, with every field the comment lines carry -------------------

def parse_sizeopt_full(path):
    """[(poly dict, info dict)] with info = exp_E, lognorm, skew, alpha (as printed by CADO after size optimisation)."""
    out, cur = [], {}
    with open(path, errors='replace') as f:
        for line in f:
            s = line.strip()
            m = gpunfs.POLY_KEYS.match(s)
            if m:
                cur[m.group(1)] = m.group(2)
                continue
            m = re.match(r'#\s*exp_E\s+([0-9.]+)(.*)', s)
            if m and 'Y1' in cur and 'c0' in cur:
                info = {'exp_E': float(m.group(1))}
                for key, pat in (('lognorm', r'lognorm\s+([0-9.eE+-]+)'), ('skew', r'skew\s+([0-9.eE+-]+)'),
                                 ('alpha', r'alpha\s+([0-9.eE+-]+)'), ('rroots', r'rroots\s+(\d+)')):
                    mm = re.search(pat, m.group(2))
                    if mm:
                        info[key] = float(mm.group(1))
                out.append((cur, info))
                cur = {}
    return out


def all_sizeopt(cdir):
    """Every distinct size-optimised candidate in the work dir, best (lowest) exp_E first.
    [(poly, info)], with the stage-1 file it came from."""
    seen, cands = set(), []
    for fn in sorted(glob.glob(os.path.join(cdir, '*.upload', '*.polyselect1.*'))):
        if not re.search(r'\.polyselect1\.\d+-\d+$', fn):
            continue
        for p, info in parse_sizeopt_full(fn):
            key = (p.get('Y0'), p.get('Y1'), p.get('c0'))
            if key not in seen:
                seen.add(key)
                info = dict(info)
                info['file'] = os.path.basename(fn)
                cands.append((p, info))
    cands.sort(key=lambda t: t[1]['exp_E'])
    return cands


# --- phase A: the driver's own search ----------------------------------------------------------------------------

def phase_search(c):
    """gpunfs.NFSRun.polyselect() at the 1x budget (args.polyselect_budget None => polyselect_budget(d)), nothing changed.
    Hook: gpunfs.best_sizeopt records the time the size stage ended.  Then the full candidate pool is read from the
    kept CADO work dir.  Returns the search record."""
    w = wdir(c['id'])
    os.makedirs(w, exist_ok=True)
    n, d = c['N'], c['digits']
    args = gpunfs.build_parser().parse_args([str(n), '-t', str(THREADS), '--workdir', w])
    tools = gpunfs.Tools(args)
    for f in ('state.json', 'nfs.poly'):
        if os.path.exists(os.path.join(w, f)):
            os.remove(os.path.join(w, f))
    run = gpunfs.NFSRun(n, w, args, tools)
    budget = gpunfs.polyselect_budget(d, THREADS, tools.have_cuda_la(), args.oversieve, None, None)[0]
    marks = {}
    orig = gpunfs.best_sizeopt

    def hook(files, k):
        marks.setdefault('t_sopt_end', time.monotonic())
        marks['n_files'] = len(files)
        marks['nrkeep_driver'] = k
        return orig(files, k)
    gpunfs.best_sizeopt = hook
    t0 = time.monotonic()
    try:
        run.polyselect()
    finally:
        gpunfs.best_sizeopt = orig
    t1 = time.monotonic()
    st = run.state.d
    cands = all_sizeopt(os.path.join(w, 'cado'))
    plan = gpunfs.cado_plan(d, budget, THREADS, gpunfs.cado_params(d))
    rec = {'id': c['id'], 'digits': d, 'budget': budget, 'plan': {k: plan[k] for k in ('admin', 'admax', 'adrange', 'incr', 'nvals', 'nrkeep', 'ropteffort')},
           'wall_search_total': t1 - t0, 'wall_stage1_sopt': marks.get('t_sopt_end', t1) - t0,
           'wall_driver_ropt': t1 - marks.get('t_sopt_end', t1), 'n_sizeopt_pool': len(cands),
           'driver_nrkeep': marks.get('nrkeep_driver'), 'n_wu_files': marks.get('n_files'),
           'driver_poly': st.get('poly'), 'driver_E_ropt': st.get('murphy'), 'driver_stop': st.get('poly_budget', {}).get('stop'),
           'host_load1': os.getloadavg()[0]}
    with open(os.path.join(w, 'pool.jsonl'), 'w') as f:
        for rank, (p, info) in enumerate(cands, 1):
            f.write(json.dumps({'size_rank': rank, 'poly': p, **info}) + '\n')
    # keep the stage-1 outputs (small text), drop the rest of the CADO work dir
    keep = os.path.join(w, 'stage1_files')
    os.makedirs(keep, exist_ok=True)
    for fn in glob.glob(os.path.join(w, 'cado', '*.upload', '*.polyselect1.*')):
        shutil.copy(fn, keep)
    shutil.rmtree(os.path.join(w, 'cado'), ignore_errors=True)
    jsave(os.path.join(w, 'search.json'), rec)
    return rec


# --- phase B: root optimisation of the top-M pool candidates plus a random sample of the rest ------------------------

def _blocks(path):
    """Parse a polyselect_ropt log: ({k: input-info}, {k: root-optimised poly + info}); k = index in the input file."""
    ins, outs = {}, {}
    cur, kind, k = None, None, None
    for line in open(path, errors='replace'):
        s = line.strip()
        m = re.match(r'### (input|root-optimized) polynomial (\d+) ###', s)
        if m:
            kind, k, cur = m.group(1), int(m.group(2)), {}
            (ins if kind == 'input' else outs)[k] = cur
            continue
        if cur is None:
            continue
        if s.startswith('### Best'):
            cur = None
            continue
        t = s[2:].strip() if s.startswith('# #') or (kind == 'input' and s.startswith('# ')) else s
        t = t.lstrip('# ').strip() if kind == 'input' else t
        m = gpunfs.POLY_KEYS.match(t)
        if m:
            cur[m.group(1)] = m.group(2)
            continue
        m = re.search(r'side \d+ lognorm ([0-9.]+), (?:exp_E|E) ([0-9.]+), alpha (-?[0-9.]+) \(proj (-?[0-9.]+)\), (\d+) real roots', t)
        if m:
            cur.update(lognorm=float(m.group(1)), E_size=float(m.group(2)), alpha=float(m.group(3)),
                       alpha_proj=float(m.group(4)), rroots=int(m.group(5)))
            continue
        m = re.search(r'MurphyE\(.*\)=([0-9.eE+-]+)', t)
        if m:
            cur['MurphyE_cado'] = float(m.group(1))
    return ins, outs


def phase_ropt(c, batch=24):
    """Root-optimise (same tool and parameters as the driver) the best M candidates by size score plus 20 random
    candidates from the rest of the pool; one polyselect_ropt process (-t 8, pinned like the driver) per batch."""
    tphase = time.monotonic()
    w = wdir(c['id'])
    d, n = c['digits'], c['N']
    pool = [json.loads(l) for l in open(os.path.join(w, 'pool.jsonl'))]
    M = ROPT_CAP[d]
    rng = random.Random('T0-ropt-' + c['id'])
    rest = list(range(M, len(pool)))
    pick = list(range(min(M, len(pool)))) + sorted(rng.sample(rest, min(20, len(rest))))
    kinds = {i: ('top' if i < M else 'random') for i in pick}
    search = jload(os.path.join(w, 'search.json'))
    plan = search['plan']
    cp = gpunfs.cado_params(d)
    area = 2.0 ** (cp['A'] if 'A' in cp else 2 * cp.get('I', 12) - 1) * cp.get('qmin', 1e6)
    bf, bg = 2.0 ** cp.get('lpb1', 27), 2.0 ** cp.get('lpb0', 26)
    cpus, _ = gpunfs.ropt_pin_cpus(THREADS)
    pin = ['taskset', '-c', cpus] if cpus and shutil.which('taskset') else []
    odir = os.path.join(w, 'ropt')
    os.makedirs(odir, exist_ok=True)
    results, wall_total = {}, 0.0
    for b0 in range(0, len(pick), batch):
        idx = pick[b0:b0 + batch]
        done = os.path.join(odir, 'b%03d.done' % b0)
        inp, out = os.path.join(odir, 'b%03d.in' % b0), os.path.join(odir, 'b%03d.log' % b0)
        if not os.path.exists(done):
            gpunfs.write_ropt_input([(pool[i]['exp_E'], pool[i]['poly']) for i in idx], inp)
            cmd = pin + [Tools_ropt(), '-t', str(THREADS), '-inputpolys', inp,
                         '-ropteffort', '%g' % plan['ropteffort'], '-area', '%.1f' % area, '-Bf', '%.1f' % bf, '-Bg', '%.1f' % bg]
            t0 = time.monotonic()
            with open(out, 'w') as f:
                r = subprocess.run(cpu(cmd, 900), stdout=f, stderr=subprocess.STDOUT, cwd=w)
            jsave(done, {'wall': time.monotonic() - t0, 'rc': r.returncode, 'n': len(idx)})
        wall_total += jload(done)['wall']
        ins, outs = _blocks(out)
        for k, i in enumerate(idx):
            if k in outs and 'Y1' in outs[k] and 'MurphyE_cado' in outs[k]:
                results[i] = (ins.get(k, {}), outs[k])
    rows = []
    for i in pick:
        p = pool[i]
        row = {'id': c['id'], 'digits': d, 'pool_index': i, 'size_rank': p['size_rank'], 'pool_size': len(pool),
               'sample_kind': kinds[i], 'size_exp_E': p['exp_E'], 'size_lognorm': p['lognorm'], 'size_skew': p['skew'],
               'size_poly': p['poly'], 'in_driver_ropt_set': i < plan['nrkeep'], 'ropt_ok': i in results}
        if i in results:
            inb, ob = results[i]
            row['size_alpha'] = inb.get('alpha')
            row['ropt_poly'] = {k: v for k, v in ob.items() if re.fullmatch(r'n|skew|c[0-9]|Y[01]', k)}
            row['ropt_lognorm'], row['ropt_exp_E'], row['ropt_alpha'] = ob.get('lognorm'), ob.get('E_size'), ob.get('alpha')
            row['ropt_rroots'], row['E_cado_print'] = ob.get('rroots'), ob.get('MurphyE_cado')
            e, sk = psel.murphy(row['ropt_poly'], n, d)
            row['E'], row['skew_common'] = e, sk
        rows.append(row)
    ok = sorted((r for r in rows if r.get('E')), key=lambda r: -r['E'])
    for rk, r in enumerate(ok, 1):
        r['E_rank'] = rk
    for rk, r in enumerate(sorted((r for r in rows if r.get('E')), key=lambda r: r['size_rank']), 1):
        r['size_rank_in_ropted'] = rk
    with open(os.path.join(w, 'cands.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    rec = {'wall_ropt_extended': wall_total, 'wall_phase_total': time.monotonic() - tphase, 'n_ropt_requested': len(pick), 'n_ropt_ok': len(ok),
           'best_E': ok[0]['E'] if ok else None}
    jsave(os.path.join(w, 'ropt.json'), rec)
    return rec


_TOOLS = []


def Tools_ropt():
    if not _TOOLS:
        a = gpunfs.build_parser().parse_args(['1' * 100, '-t', str(THREADS)])
        _TOOLS.append(gpunfs.Tools(a).ropt)
    return _TOOLS[0]


# --- phase C: measured yield ------------------------------------------------------------------------------------

def select_yield(c):
    w = wdir(c['id'])
    sel = os.path.join(w, 'yield_sel.json')
    if os.path.exists(sel):
        return jload(sel)
    rows = [json.loads(l) for l in open(os.path.join(w, 'cands.jsonl'))]
    ok = sorted((r for r in rows if r.get('E')), key=lambda r: -r['E'])
    top = [r['pool_index'] for r in ok[:N_TOP]]
    rest = [r['pool_index'] for r in ok[N_TOP:]]
    seed = 'T0-yieldpick-' + c['id']
    rnd = random.Random(seed).sample(rest, min(N_RAND, len(rest)))
    s = {'seed': seed, 'top': top, 'rand': sorted(rnd), 'usable': len(ok)}
    jsave(sel, s)
    return s


def yield_items(c):
    """[(pool_index, kind, rep)] in run order; first composite of a size repeats its top 3 once."""
    s = select_yield(c)
    items = [(i, 'top15', 0) for i in s['top']] + [(i, 'rand5', 0) for i in s['rand']]
    if c['id'].endswith('_00'):
        items += [(i, 'top15', 1) for i in s['top'][:3]]
    return items


def run_yield(c, i, kind, rep):
    w = wdir(c['id'])
    yd = os.path.join(w, 'y', 'p%04d_r%d' % (i, rep))
    res = os.path.join(yd + '.json')
    if os.path.exists(res):
        return jload(res)
    rows = {json.loads(l)['pool_index']: json.loads(l) for l in open(os.path.join(w, 'cands.jsonl'))}
    r = rows[i]
    os.makedirs(os.path.dirname(yd), exist_ok=True)
    if os.path.exists(yd):
        shutil.rmtree(yd)
    os.makedirs(yd)
    pf = os.path.join(yd, 'cand.poly')
    with open(pf, 'w') as f:
        for k in ['n', 'skew'] + sorted((k for k in r['ropt_poly'] if re.fullmatch(r'c[0-9]', k)), key=lambda k: int(k[1:])) + ['Y0', 'Y1']:
            f.write('%s: %s\n' % (k, c['N'] if k == 'n' else r['ropt_poly'][k]))
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, os.path.join(HERE, 'yieldwrap.py'), c['id'], pf, yd, '--tag', 'p%d' % i],
                       capture_output=True, text=True)
    wall_outer = time.monotonic() - t0
    line = (p.stdout.strip().splitlines() or [''])[-1].split('\t')
    out = {'id': c['id'], 'pool_index': i, 'kind': kind, 'rep': rep, 'rc_yield_py': p.returncode, 'wall_outer': wall_outer}
    try:
        out.update(E_yield_py=float(line[2]), wall_yield_py=float(line[3]), raw=int(line[4]), unique=int(line[5]),
                   q_width=int(line[6]), urel_per_q=float(line[7]), sec_per_urel_yield_py=float(line[8]), rc_bench=line[9])
        bo = open(os.path.join(yd, 'bench.out')).read()
        m = re.findall(r'driver wall clock\s+([0-9.]+) s', bo)
        out['wall_bench'] = float(m[-1]) if m else None
        out['sec_per_urel'] = out['wall_bench'] / max(out['unique'], 1) if out['wall_bench'] else out['sec_per_urel_yield_py']
    except Exception as e:  # noqa
        out['error'] = 'parse: %r; stderr tail: %s' % (e, p.stderr[-300:])
    for f in ('yield.rels', 'alg.roots1'):
        try:
            os.remove(os.path.join(yd, f))
        except OSError:
            pass
    jsave(res, out)
    return out
