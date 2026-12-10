#!/usr/bin/env python3
"""Shared helpers for the msieve-vs-CADO polynomial-selection comparison (bench/polysel/COMPARISON.md).

Formats
  msieve .m   stage-1 hit:           ad p m
  msieve .ms  size-optimised poly:   a_d a_{d-1} .. a_0 Y1 Y0 alpha norm      (Y1 = rational leading coeff)
  msieve .p   root-optimised blocks: '# norm N alpha A e E rroots R' skew: S c0..cd Y0 Y1
  CADO raw    n: / c0..cd / Y0 / Y1 / '# exp_E x' (polyselect_ropt -inputpolys), CADO .poly adds skew
msieve's A_i / R0 / R1 are CADO's c_i / Y0 / Y1 (checked: same F(-Y0,Y1) = 0 mod N).
The one evaluator: CADO `skewness` (skew recomputed) then CADO `score` at the area/Bf/Bg that
gpunfs._root_opt uses for that size (params.cNNN: area = 2^(2I-1) x qmin, Bf = 2^lpb1, Bg = 2^lpb0).
"""
import os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
import gpunfs  # noqa: E402

CADO_BIN = os.path.join(gpunfs.CADO_DIR, 'build', 'local', 'polyselect')
SCORE, SKEWNESS = os.path.join(CADO_BIN, 'score'), os.path.join(CADO_BIN, 'skewness')
MSIEVE, MSIEVE_CUDA = (os.path.join(REPO, 'third_party', p, 'msieve') for p in ('msieve', 'msieve-cuda'))
LOCK = os.environ.get('GPU_LOCK', os.path.join(REPO, 'bench', 'optbench', 'out', '.gpu.lock'))


def number(name):
    """Our own numbers; c110 is oracle/c110.job's N (the one the RUNBOOK tradeoff tables use)."""
    if name == 'c110':
        for l in open(os.path.join(REPO, 'oracle', 'c110.job')):
            if l.startswith('n:'):
                return int(l.split()[1])
    for l in open(os.path.join(REPO, 'bench', 'nfsdriver_tests', 'numbers.tsv')):
        f = l.rstrip('\n').split('\t')
        if f[0] == name:
            return int(f[2])
    raise KeyError(name)


def eval_params(d):
    """(area, Bf, Bg) exactly as gpunfs.NFSRun._root_opt derives them."""
    cp = gpunfs.cado_params(d)
    area = 2.0 ** (cp['A'] if 'A' in cp else 2 * cp.get('I', 12) - 1) * cp.get('qmin', 1e6)
    return area, 2.0 ** cp.get('lpb1', 27), 2.0 ** cp.get('lpb0', 26)


def poly_text(p, n=None):
    ks = ['n', 'skew'] + sorted((k for k in p if re.fullmatch(r'c[0-9]', k)), key=lambda k: int(k[1:])) + ['Y0', 'Y1']
    q = dict(p)
    if n is not None:
        q['n'] = str(n)
    return ''.join('%s: %s\n' % (k, q[k]) for k in ks if k in q)


def murphy(p, n, d, skew_recompute=True):
    """Murphy E of poly dict p under the common evaluator (CADO normalisation)."""
    area, bf, bg = eval_params(d)
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, 'a.poly'), os.path.join(td, 'b.poly')
        q = dict(p)
        q.setdefault('skew', '1')
        open(a, 'w').write(poly_text(q, n))
        src = a
        if skew_recompute:
            r = subprocess.run([SKEWNESS, a, b], capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(b):
                src = b
        r = subprocess.run([SCORE, '-Bf', '%.1f' % bf, '-Bg', '%.1f' % bg, '-area', '%.6g' % area, src],
                           capture_output=True, text=True)
        try:
            e = float(r.stdout.strip().splitlines()[-1])
        except Exception:
            return None, None
        sk = None
        for l in open(src):
            if l.startswith('skew:'):
                sk = l.split()[1]
        return e, sk


def read_ms(path):
    """[(poly dict (c*, Y0, Y1), alpha, norm)] from an msieve .ms file."""
    out = []
    for line in open(path, errors='replace'):
        t = line.split()
        if len(t) < 7:
            continue
        try:
            d = len(t) - 5
            cs = t[:d + 1]
            int(t[0])
            p = {'c%d' % (d - i): cs[i] for i in range(d + 1)}
            p['Y1'], p['Y0'] = t[d + 1], t[d + 2]
            out.append((p, float(t[d + 3]), float(t[d + 4])))
        except ValueError:
            continue
    return out


def read_msieve_p(path):
    """Root-optimised polys in an msieve .p file: [(msieve e, poly dict with skew)]."""
    out, cur, e = [], {}, None
    for line in open(path, errors='replace'):
        s = line.strip()
        m = re.match(r'#\s*norm\s+\S+\s+alpha\s+\S+\s+e\s+(\S+)', s)
        if m:
            if cur.get('Y1') is not None and e is not None:
                out.append((e, cur))
            cur, e = {}, float(m.group(1))
            continue
        m = re.match(r'(skew|c[0-9]|Y[01]):\s*(\S+)', s)
        if m:
            cur[m.group(1)] = m.group(2)
    if cur.get('Y1') is not None and e is not None:
        out.append((e, cur))
    return out


def write_ms(cands, path, mode='w'):
    """CADO size-optimised candidates [(exp_E, poly)] -> msieve .ms lines (alpha, norm placeholders)."""
    with open(path, mode) as f:
        for e, p in cands:
            d = gpunfs.poly_degree(p)
            f.write(' '.join(p['c%d' % i] for i in range(d, -1, -1)) + ' %s %s 0 %g\n' % (p['Y1'], p['Y0'], e))


def read_msieve_best(fb):
    """The polynomial msieve itself selected (msieve.fb/.fb file): N, SKEW, R0, R1, A0..Ad."""
    p = {}
    for l in open(fb):
        t = l.split()
        if len(t) == 2 and t[0] == 'SKEW':
            p['skew'] = t[1]
        elif len(t) == 2 and t[0] in ('R0', 'R1'):
            p['Y' + t[0][1]] = t[1]
        elif len(t) == 2 and re.fullmatch(r'A[0-9]', t[0]):
            p['c' + t[0][1]] = t[1]
    return p


if __name__ == '__main__':
    # psel.py E NAME POLYFILE  -> Murphy E under the common evaluator
    name, f = sys.argv[2], sys.argv[3]
    poly, _ = gpunfs.parse_poly_file(f)
    n = number(name)
    print('%.4g' % murphy(poly, n, gpunfs.ndigits(n))[0])
