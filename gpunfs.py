#!/usr/bin/env python3
"""gpunfs.py -- factor one integer N with the Number Field Sieve, end to end.

A cado-nfs.py-like driver for this repository: CADO-NFS polynomial selection
(cado-nfs.py stage 1 + our own root optimisation, sized to 12% of the
expected run time), a size-indexed parameter table, GPU
lattice sieving with bench/bench in resumable special-q chunks, msieve
filtering (-nc1), linear algebra (-nc2, GPU msieve-cuda when the matrix fits)
and parallel square roots (-nc3).  See RUNBOOK.md, "One-command factoring".

Python 3 standard library only; gmpy2 is used when importable.
"""

import argparse
import fcntl
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

try:
    import gmpy2  # type: ignore
    HAVE_GMPY2 = True
except Exception:  # pragma: no cover - fallback path
    gmpy2 = None
    HAVE_GMPY2 = False

REPO = os.path.dirname(os.path.abspath(__file__))
T0_NS = time.monotonic_ns()

MIN_DIGITS = 90          # below this GNFS is the wrong tool
TABLE_MAX_DIGITS = 230   # largest table row
BYTES_PER_REL = 120      # msieve.dat bytes per relation (c110 measured 107)
MSIEVE_DISK_FACTOR = 1.9 # relations + msieve's .d/.lp/.cyc/.mat/.dep (RUNBOOK: ~15 GB per 8 GB)
NC1_BYTES_PER_REL = 36   # msieve -nc1 RSS per raw relation (lafilter REPORT)

HB_SECS = [60.0]         # heartbeat interval (--heartbeat)
EXIT_OK, EXIT_ERROR, EXIT_UNSUITABLE, EXIT_DRYRUN, EXIT_INTERRUPTED = 0, 1, 2, 3, 130


# ----------------------------------------------------------------------------
# Output: every stdout line carries a 9-character elapsed-time stamp.
# ----------------------------------------------------------------------------

def stamp_text(elapsed_ns):
    """Elapsed time as exactly 7 characters: 6 digits and one decimal point
    (1.23456, 123.456, 123456.).  From 1,000,000 s the whole seconds are
    printed without a point (7 digits up to 9,999,999 s).  Truncates, never
    rounds, so 9.9999996 s prints 9.99999, not the 8-character 10.00000."""
    if elapsed_ns < 0:
        elapsed_ns = 0
    whole = elapsed_ns // 1_000_000_000
    k = len(str(whole))
    if k >= 7:
        return str(whole)
    nf = 6 - k
    v = elapsed_ns // (10 ** (9 - nf))
    if nf == 0:
        return '%d.' % v
    return '%d.%0*d' % (v // 10 ** nf, nf, v % 10 ** nf)


class Console:
    """Stamps, prints and flushes every line; mirrors them to WORKDIR/console.log."""

    def __init__(self):
        self.lock = threading.RLock()
        self.files = []
        self.pending = []

    def emit(self, msg=''):
        t = '[' + stamp_text(time.monotonic_ns() - T0_NS) + 's] '
        with self.lock:
            for line in str(msg).split('\n'):
                s = (t + line).rstrip() + '\n'
                try:
                    sys.stdout.write(s)
                    sys.stdout.flush()
                except BrokenPipeError:  # e.g. piped into head: keep running, drop stdout
                    try:
                        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
                    except Exception:
                        pass
                if self.files:
                    for f in self.files:
                        f.write(s)
                        f.flush()
                else:
                    self.pending.append(s)

    def attach(self, path):
        with self.lock:
            f = open(path, 'a')
            for s in self.pending:
                f.write(s)
            f.flush()
            self.files.append(f)
            self.pending = []

    def detach_all(self):
        with self.lock:
            for f in self.files:
                f.close()
            self.files = []


CON = Console()
emit = CON.emit


def banner(text):
    emit('=' * 8 + ' ' + text + ' ' + '=' * max(4, 70 - len(text)))


def fmt_secs(s):
    if s is None:
        return '--'
    s = float(s)
    if s < 120:
        return '%.1f s' % s
    if s < 7200:
        return '%dm%02ds' % (s // 60, s % 60)
    if s < 172800:
        return '%dh%02dm' % (s // 3600, (s % 3600) // 60)
    return '%.1f d' % (s / 86400)


def fmt_count(n):
    n = float(n)
    for div, suf in ((1e9, 'G'), (1e6, 'M'), (1e3, 'k')):
        if abs(n) >= div:
            return '%.2f%s' % (n / div, suf)
    return '%d' % n


# ----------------------------------------------------------------------------
# Number theory (gmpy2 when importable, pure Python otherwise)
# ----------------------------------------------------------------------------

SMALL_PRIMES = None


def primes_upto(n):
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b'\x00\x00'
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, n + 1, i)))
    return [i for i in range(n + 1) if sieve[i]]


def small_primes():
    global SMALL_PRIMES
    if SMALL_PRIMES is None:
        SMALL_PRIMES = primes_upto(10 ** 6)
    return SMALL_PRIMES


def is_probable_prime(n, rounds=40):
    """Strong probable-prime test: gmpy2.is_prime(n, rounds) or Miller-Rabin
    with `rounds` random bases (plus trial division by small primes)."""
    if n < 2:
        return False
    if HAVE_GMPY2:
        return bool(gmpy2.is_prime(n, rounds))
    for p in small_primes()[:200]:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = random.SystemRandom()
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def iroot(n, k):
    """(floor(n^(1/k)), exact?)"""
    if HAVE_GMPY2:
        r, exact = gmpy2.iroot(n, k)
        return int(r), bool(exact)
    if n < 2:
        return n, True
    x = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        y = ((k - 1) * x + n // x ** (k - 1)) // k
        if y >= x:
            break
        x = y
    while x ** k > n:
        x -= 1
    while (x + 1) ** k <= n:
        x += 1
    return x, x ** k == n


def ndigits(n):
    return len(str(n))


def trial_divide(n, primes):
    """Divide out every prime in `primes`.  Returns ([(p, e)], cofactor).  When
    the loop stops because p^2 > cofactor, the cofactor (if > 1) is prime and
    is returned as a found factor too."""
    found = []
    for p in primes:
        if p * p > n:
            if n > 1:
                found.append((n, 1))
                n = 1
            break
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            found.append((p, e))
    return found, n


def perfect_power(n):
    """Largest k with n = r^k; returns (r, k) (k = 1 if n is not a power)."""
    best_r, best_k = n, 1
    changed = True
    while changed and best_r > 3:
        changed = False
        for k in primes_upto(best_r.bit_length()):
            r, exact = iroot(best_r, k)
            if exact:
                best_r, best_k = r, best_k * k
                changed = True
                break
    return best_r, best_k


# ----------------------------------------------------------------------------
# Parameter table
# ----------------------------------------------------------------------------
# One row per anchor size.  Sources: CADO-NFS parameters/factor/params.cNNN
# (lim0 -> rlim, lim1 -> alim, lpb0/1, sieve.mfb0/1, sieve.lambda0/1, qmin,
# rels_wanted) and this repo's measured jobs (oracle/c110, c135, c143, c147,
# c183, c194, c220 + bench/optbench/suite.tsv flags + lafilter REPORT first-
# filter-success counts).  `target` is the RAW relation count at which msieve
# -nc1 is expected to succeed with this siever (duplicates included).
# J = 0 means bench's default 2^(logI-1).  lambda None = bench derives the
# survivor allowance (RUNBOOK "Lambda: we ignore it"); CADO lambdas are passed
# as --lambda0/--lambda1 from c125 to c170, as the suite does for c135/c143.

ROW_KEYS = ('d', 'rlim', 'alim', 'lpbr', 'lpba', 'mfbr', 'mfba', 'logI', 'J', 'region',
            'lambda0', 'lambda1', 'qmin', 'target', 'source')
_ROWS = [
    (90, 404327, 811066, 23, 23, 46, 46, 12, 0, 12, None, None, 200000, 1300000,
     'CADO c90 bounds, I12 (CADO I11); target 1.5x CADO guess 0.81*sum(2^lpb/ln 2^lpb) (unmeasured)'),
    (95, 450000, 550000, 24, 25, 47, 48, 12, 0, 12, None, None, 100000, 3200000,
     'CADO c95 bounds, I12; target 1.45x rels_wanted 2.2M (as measured at c100)'),
    (100, 650000, 800000, 25, 26, 48, 51, 12, 0, 12, None, None, 180000, 5200000,
     'CADO c100 bounds, I12 (CADO I11); gpunfs c100 run: nc1 failed at 4.03M raw, first success 5.23M (1.45x rels_wanted)'),
    (105, 1000000, 1400000, 26, 26, 49, 50, 13, 0, 13, None, None, 150000, 7500000,
     'CADO c105 bounds, I13 as c110; target 1.4x rels_wanted 5.4M (between c100 and c110 measured)'),
    (110, 1300000, 2000000, 26, 27, 50, 52, 13, 0, 13, None, None, 240000, 10000000,
     'oracle/c110.job = CADO c110, suite I13/region 13; nc1 first success 9.53M raw (lafilter)'),
    (115, 2000000, 2700000, 27, 27, 52, 53, 13, 0, 13, None, None, 480000, 13000000,
     'CADO c115, I13; target 1.15x rels_wanted 11.4M'),
    (120, 2500000, 3400000, 27, 28, 52, 54, 13, 0, 13, None, None, 600000, 16500000,
     'CADO c120, I13; target 1.1x rels_wanted 15M'),
    (125, 3500000, 6000000, 28, 29, 53, 57, 13, 0, 13, 1.89, 1.96, 3000000, 27000000,
     'CADO c125, I13, qmin alim/2; target = rels_wanted'),
    (130, 6000000, 7500000, 28, 29, 54, 57, 13, 0, 13, 1.93, 1.96, 3750000, 30000000,
     'CADO c130, I13, qmin alim/2; target = rels_wanted'),
    (135, 9000000, 12000000, 29, 30, 55, 58, 13, 4096, 13, 1.89, 1.94, 6000000, 51000000,
     'oracle/c135.job + suite (q from 6M); nc1 first success 50.9M raw'),
    (140, 11000000, 14000000, 30, 30, 57, 58, 13, 0, 13, 1.90, 1.935, 7000000, 66000000,
     'CADO c140, I13; target 0.93x rels_wanted (lafilter)'),
    (143, 14000000, 18000000, 30, 30, 57, 58, 14, 4096, 13, 1.905, 1.94, 8000000, 70000000,
     'oracle/c143.job + suite (I14 J4096 region 13, q from 8M); first success 70.3M raw'),
    (147, 16700000, 33500000, 29, 30, 56, 59, 14, 0, 14, None, None, 22000000, 58000000,
     'oracle/c147.job + suite (q from 22M); first success 57.4M raw'),
    (150, 28000000, 36000000, 31, 31, 59, 60, 14, 0, 14, 1.91, 1.94, 18000000, 152000000,
     'CADO c150, I14, qmin alim/2; target 0.93x rels_wanted'),
    (155, 33000000, 40000000, 31, 31, 60, 60, 14, 0, 14, 1.94, 1.95, 20000000, 153000000,
     'CADO c155; target 0.93x rels_wanted'),
    (160, 38000000, 50000000, 31, 32, 60, 61, 14, 0, 14, 1.95, 1.92, 25000000, 209000000,
     'CADO c160; target 0.93x rels_wanted'),
    (165, 48000000, 38000000, 31, 32, 61, 90, 14, 0, 14, 1.97, 2.80, 19000000, 270000000,
     'CADO c165 (3LP algebraic); target 0.93x rels_wanted'),
    (170, 59000000, 48000000, 31, 32, 61, 90, 14, 0, 14, 1.98, 2.83, 24000000, 293000000,
     'CADO c170 (3LP algebraic); target 0.93x rels_wanted'),
    (175, 48100000, 67600000, 30, 31, 60, 90, 14, 0, 14, None, None, 39200000, 160000000,
     'CADO c175; no rels_wanted: 1.3x CADO guess'),
    (183, 67100000, 134200000, 31, 32, 60, 92, 15, 0, 14, None, None, 120000000, 350000000,
     'repo c183 suite bounds (CADO c180 mfb1 99 breaks ceil(mfb/lpb)<=3), I15; RUNBOOK/lafilter target 350M'),
    (194, 160000000, 240000000, 32, 33, 63, 95, 16, 0, 14, None, None, 150000000, 650000000,
     'oracle/c194.job + suite (I16, q from 150M); lafilter target 650M'),
    (200, 200000000, 300000000, 32, 33, 63, 95, 16, 0, 14, None, None, 150000000, 800000000,
     'c194 row with lims x1.25 (unmeasured); target 800M'),
    (210, 260000000, 550000000, 34, 35, 76, 104, 16, 0, 14, None, None, 275000000, 1800000000,
     'CADO c210 bounds at I16 (as c220); target ~ CADO guess 1.74G'),
    (220, 500000000, 800000000, 34, 35, 77, 102, 16, 32768, 14, None, None, 400000000, 2200000000,
     'oracle/c220.job = CADO c220, I16 J32768; target 2.2G (c220.notes, unvalidated)'),
    (230, 980000000, 1644872548, 35, 36, 79, 108, 16, 0, 14, None, None, 822436274, 4000000000,
     'CADO c230 bounds (mfb1 111 capped to 108 = 3*lpb); expected not to fit 8 GB'),
]
ROWS = [dict(zip(ROW_KEYS, r)) for r in _ROWS]


def validate_rows():
    for r in ROWS:
        for s in ('r', 'a'):
            lim, lpb, mfb = r[s + 'lim'], r['lpb' + s], r['mfb' + s]
            assert lpb <= 64 and mfb <= 127, r['d']
            assert -(-mfb // lpb) <= 3, ('ceil(mfb/lpb) > 3', r['d'], s)
            assert lim * lim > 2 ** lpb, ('lim^2 <= 2^lpb', r['d'], s)
            assert mfb >= lpb, r['d']
        assert r['region'] <= r['logI']


validate_rows()


def select_row(d):
    """CADO-style: the nearest anchor by digit count (ties to the larger)."""
    return dict(min(ROWS, key=lambda r: (abs(r['d'] - d), -r['d'])))


def pi_approx(x):
    L = math.log(x)
    return x / L * (1 + 1 / L + 2 / L ** 2)


def interp_log(table, d):
    """Log-linear interpolation in d over {d: value}; extrapolates with the end slopes."""
    ks = sorted(table)
    if d <= ks[0]:
        a, b = ks[0], ks[1]
    elif d >= ks[-1]:
        a, b = ks[-2], ks[-1]
    else:
        a = max(k for k in ks if k <= d)
        b = min(k for k in ks if k > d)
        if a == d:
            return table[a]
    la, lb = math.log(table[a]), math.log(table[b])
    return math.exp(la + (lb - la) * (d - a) / (b - a))


# Measured on this RTX 3070 (lafilter REPORT, suite, c220.notes, gpunfs c100 run); anything
# outside c100-c147 is a projection.
# c147: 120.4 us/rel = this driver's own 148-digit run (2026-12-07, 7311 s of bench for 60.73M raw
# relations over q=22.0M..34.8M); the earlier lafilter figure was 87.0 (the polynomial there had
# exp_E 38.73, this one 38.45, so the polynomial does not explain the 38% difference).
SIEVE_US_PER_REL = {100: 7.6, 110: 10.4, 135: 34.0, 143: 51.0, 147: 120.4, 183: 1210.0, 194: 2130.0, 220: 7970.0}
SIEVE_MS_PER_Q = {110: 3.0, 135: 3.5, 143: 5.0, 147: 9.8, 183: 80.0, 194: 250.0, 220: 240.0}
# Yield decay with q.  The relations per unit q fall as q grows (larger special-q means larger
# norms): y(q) = y0 * (q/q0)^-beta, bench time per unit q stays flat.  Fitted (weighted least
# squares on log-log) from the 17 chunks of the c147 driver run: 5.21 rel/q at q=22.15M down
# to 4.42 at 34.4M, beta 0.348, 0.5727 ms of bench time per unit q (+-1.5% over the run).
# Rows without an entry keep the flat us/rel of SIEVE_US_PER_REL (not measured as a function of q).
SIEVE_Q_CAL = {147: {'q0': 22.0e6, 'y0': 5.18, 'beta': 0.348, 'sec_per_q': 5.727e-4}}


def sieve_q_for_rels(cal, rels):
    """End of the special-q range that yields `rels` raw relations from q0 under the decay model."""
    b, q0 = cal['beta'], cal['q0']
    return q0 * (1.0 + rels * (1.0 - b) / (cal['y0'] * q0)) ** (1.0 / (1.0 - b))


def sieve_rels_for_q(cal, q):
    b, q0 = cal['beta'], cal['q0']
    return cal['y0'] * q0 / (1.0 - b) * ((q / q0) ** (1.0 - b) - 1.0)


def sieve_projection(p, d, rels):
    """Projected bench seconds to collect `rels` raw relations on parameter row p, and the q-range
    it implies: {'secs', 'q0', 'q_end', 'y_start', 'y_end', 'model'}.  Calibrated rows use the q-decay
    model above; the others a flat us/rel from the table (q_end None)."""
    cal = SIEVE_Q_CAL.get(p['d'])
    if cal:
        qe = sieve_q_for_rels(cal, rels)
        y = lambda q: cal['y0'] * (q / cal['q0']) ** -cal['beta']
        return {'secs': cal['sec_per_q'] * (qe - cal['q0']), 'q0': cal['q0'], 'q_end': qe,
                'y_start': y(cal['q0']), 'y_end': y(qe), 'model': 'q-decay'}
    return {'secs': interp_log(SIEVE_US_PER_REL, d) * 1e-6 * rels, 'q0': p['qmin'], 'q_end': None,
            'y_start': None, 'y_end': None, 'model': 'flat'}
LA_GPU_SECS = {100: 3, 110: 10, 135: 859, 143: 2167, 147: 3011, 183: 25200}
LA_CPU_SECS = {110: 79, 135: 2759, 143: 5599, 147: 8350, 183: 64800, 194: 233000, 220: 2.9e6}
SQRT_SECS_PER_DEP = {100: 4, 110: 12, 135: 150, 143: 206, 147: 265, 183: 900, 220: 6000}
# msieve -nc1 per raw relation: c100 18-27 s / 4-5.7M (gpunfs c100 run), c110 51-54 s / 9.5-10M, c135 362 s / 51M, c143 456 s / 70M,
# c147 486 s / 57M (lafilter stages.tsv; single-threaded, so flat beyond the measurements).
NC1_US_PER_REL = {100: 4.9, 110: 5.4, 135: 7.1, 147: 8.0, 220: 8.0}
NC1_SERIAL_ATTEMPTS = 2   # wall: the attempt at the first success + the final one after oversieving
GPU_LA_MAX_COLS = 10e6    # 8 GB holds ~1.0G nonzeros, ~10M columns (lafilter REPORT section 3)

# Polynomial selection gets a fixed fraction of the job's expected total wall time
# (a chosen rule: 10-15 %, target 12 %).  The 15 s floor is a choice, not a measured
# minimum: it leaves CADO (~1 s start-up) a few rounds of stage-1 work units and a
# root optimisation (the c100 run under it used 13 s); it binds below ~c101 only.
POLY_FRACTION = 0.12
POLY_FRACTION_RANGE = (0.10, 0.15)
POLY_FLOOR_SECS = 15.0


def expected_stage_seconds(d, threads=8, gpu_la_available=True, oversieve=5.0, target=None):
    """Projected wall seconds of every stage after polynomial selection for a d-digit
    GNFS job on this host, from the measured tables above (c100-c147 measured, larger
    sizes extrapolated).  Returns a dict: sieve, filter, linalg, sqrt, la_on, rels."""
    p = select_row(d)
    rels = (target or p['target']) * (1 + oversieve / 100.0)
    sp = sieve_projection(p, d, rels)
    sieve = sp['secs']
    filt = NC1_SERIAL_ATTEMPTS * interp_log(NC1_US_PER_REL, d) * 1e-6 * rels
    if gpu_la_available and matrix_estimate(p) <= GPU_LA_MAX_COLS:
        la, on = interp_log(LA_GPU_SECS, d), 'GPU'
    else:
        # LA_CPU_SECS is at -t 8; Lanczos is memory bound (c110: -t4 99 s, -t8 67 s, -t16 55 s)
        la, on = interp_log(LA_CPU_SECS, d) * (8.0 / max(1, threads)) ** 0.35, 'CPU'
    sqrt = interp_log(SQRT_SECS_PER_DEP, d) * 1.5
    return {'sieve': sieve, 'filter': filt, 'linalg': la, 'sqrt': sqrt, 'la_on': on, 'rels': rels, 'sieve_model': sp}


def expected_total_seconds(d, threads=8, gpu_la_available=True, oversieve=5.0, target=None):
    """Expected wall time of the whole job, polynomial selection included, when
    polyselect takes POLY_FRACTION of it: total = (sieve+filter+LA+sqrt) / (1 - fraction)."""
    s = expected_stage_seconds(d, threads, gpu_la_available, oversieve, target)
    return (s['sieve'] + s['filter'] + s['linalg'] + s['sqrt']) / (1 - POLY_FRACTION)


def polyselect_budget(d, threads=8, gpu_la_available=True, oversieve=5.0, target=None, override=None):
    """(budget seconds, derivation text).  budget = POLY_FRACTION x expected total,
    floored at POLY_FLOOR_SECS; --polyselect-budget (override) wins."""
    total = expected_total_seconds(d, threads, gpu_la_available, oversieve, target)
    s = expected_stage_seconds(d, threads, gpu_la_available, oversieve, target)
    rest = total * (1 - POLY_FRACTION)
    why = ('expected total %s = (sieve %s + filter %s + LA(%s) %s + sqrt %s) / (1 - %.2f)'
           % (fmt_secs(total), fmt_secs(s['sieve']), fmt_secs(s['filter']), s['la_on'],
              fmt_secs(s['linalg']), fmt_secs(s['sqrt']), POLY_FRACTION))
    if override:
        return float(override), why + '; budget %s set by --polyselect-budget (%.1f%% of that total)' % (
            fmt_secs(override), 100.0 * override / (rest + override))
    b = POLY_FRACTION * total
    if b < POLY_FLOOR_SECS:
        # the floor can only ever raise the share at the smallest sizes (c90-c100)
        return POLY_FLOOR_SECS, why + '; %.0f%% = %s is below the %s floor, using the floor (%.1f%% of the total)' % (
            100 * POLY_FRACTION, fmt_secs(b), fmt_secs(POLY_FLOOR_SECS),
            100.0 * POLY_FLOOR_SECS / (rest + POLY_FLOOR_SECS))
    return b, why + '; polyselect budget %.0f%% of it = %s' % (100 * POLY_FRACTION, fmt_secs(b))


# CADO stage 1 + size optimisation, wall x threads per leading-coefficient value tried
# at CADO's default P/nq for the size (they change a lot between params files), CADO's
# work-unit latency included.  This host: cado-nfs.py -t 8 c100 18 s / 56 values, c110
# 72-75 s / 100, c135 1426 s / 210; one polyselect work unit -t 2: c150 112, c165
# 317, c183 (params.c185, nq 3125) 24, c220 (degree 6, nq 1296) 15.5 thread-s per value.
# c170 (nq 390625) and c175 (nq 3125) are guesses.
SOPT_TS_PER_AD = {100: 2.6, 110: 6.0, 135: 55.0, 150: 123.0, 165: 350.0, 170: 700.0, 175: 22.0,
                  183: 26.0, 220: 17.0}
# polyselect_ropt wall x threads per candidate at CADO's ropteffort for the size, one
# process at -t 8 (load imbalance included): c100 (eff 1.2) 24 candidates 3.5-17 s,
# c110 (eff 3) 30 in 7-28 s, c135 (eff 10) 48 in 82-149 s; -t 2 on 2 candidates: c150
# (eff 25) 116, c183 (params.c185, eff 5) 85, c220 (eff 5) 189.  Varies up to 10x.
# bench/polysel (2026-12-07, -t 8, one batch): c100 12 cands 2.0 s (eff 1.2), c110 15 in 10.5 s (eff 3), c120 20 in
# 46.0 s (eff 5.5; the older interpolation said 20 s), c135 48 in 166 s (eff 10): 1.3 / 5.6 / 18.4 / 27.7 thread-s.
ROPT_TS_PER_POLY = {100: 2.0, 110: 5.5, 120: 18.0, 135: 27.0, 150: 116.0, 183: 85.0, 220: 189.0}
CADO_OVERHEAD_SECS = 4.0     # cado-nfs.py start-up, first work-unit dispatch, teardown
ROPT_SHARE = 0.25            # at most this part of the budget for root optimisation
ROPT_MIN_CANDIDATES = 6
ROPT_GRACE_FRAC = 0.10       # a root-opt batch still running this long past the budget is killed (once a polynomial exists)
ROPT_GRACE_MIN = 5.0
# Intel hybrid CPUs list their P-core CPUs here ("0-11" on the i5-12600KF); absent on other hosts.
# Unpinned, polyselect_ropt -t 8 lands in a ~2x slower mode in about half the runs (c120 thread time 37
# or 67 s, the driver's own runs included); pinned to the P-cores it was fast in 11 of 11
# (bench/polysel/gpu_ropt/README.md).  Cause unknown; pinning is the measured fix.
PCORE_SYSFS = '/sys/devices/cpu_core/cpus'


def parse_cpulist(s):
    """Linux cpulist ("0-3,8,10-11") -> sorted list of ints."""
    out = set()
    for part in s.strip().split(','):
        if not part:
            continue
        lo, _, hi = part.partition('-')
        out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)


def format_cpulist(cpus):
    """Sorted ints -> compact cpulist ("0-11,14")."""
    runs, cpus = [], sorted(cpus)
    for c in cpus:
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ','.join('%d' % a if a == b else '%d-%d' % (a, b) for a, b in runs)


def ropt_pin_cpus(threads, sysfs=None, allowed=None):
    """(cpulist or None, reason): the P-cores polyselect_ropt should be pinned to.  None when the host
    is not hybrid (no sysfs list), when fewer P-core CPUs than threads are available (pinning would
    oversubscribe them), or when this process may already run on P-cores only."""
    sysfs = sysfs or PCORE_SYSFS
    try:
        with open(sysfs) as f:
            pcores = set(parse_cpulist(f.read()))
    except (OSError, ValueError):
        return None, 'not a hybrid CPU (no %s)' % sysfs
    if allowed is None:
        allowed = set(os.sched_getaffinity(0))
    use = pcores & set(allowed)
    if use == set(allowed):
        return None, 'already restricted to P-cores'
    if len(use) < threads:
        return None, 'only %d P-core CPUs available for -t %d' % (len(use), threads)
    return format_cpulist(use), 'P-cores'
EARLY_STOP_MIN = 0.40        # never stop on a plateau before 40 % of the budget is spent
EARLY_STOP_WINDOW = 0.30     # plateau: no gain over the last 30 % of the elapsed time
EARLY_STOP_EPS = 0.02        # exp_E gain treated as noise (exp_E +0.02 ~ Murphy E -2 %)
# Progress signal: mean exp_E of the root-opt pool (the best nrkeep candidates).  A
# narrower signal (best 4) was rejected: replayed over the default c110/c135 runs it
# sat flat while the candidate that became the best polynomial entered the pool lower
# down, and stopped before it (c110 5.407e-06 instead of 6.009e-06, c135 at 28 of the
# 36 work units the 1.988e-06 polynomial needed).
EARLY_STOP_TOPK = None


CADO_DIR = os.path.join(REPO, 'third_party', 'cado-nfs')


def cado_params(d):
    """tasks.polyselect.* keys plus I, A, qmin, lpb0, lpb1 of the params.cNNN file that
    cado-nfs.py uses for a d-digit N (the nearest one)."""
    pdir = os.path.join(CADO_DIR, 'parameters', 'factor')
    sizes = sorted(int(os.path.basename(f)[8:]) for f in glob.glob(os.path.join(pdir, 'params.c[0-9]*')))
    out = {}
    if not sizes:
        return out
    s = min(sizes, key=lambda x: abs(x - d))
    path = os.path.join(pdir, 'params.c%d' % s)
    with open(path) as f:
        for line in f:
            line = line.split('#')[0]
            m = re.match(r'\s*tasks\.polyselect\.(\w+)\s*=\s*([0-9.eE+]+)\s*$', line)
            if m:
                out[m.group(1)] = float(m.group(2))
            m = re.match(r'\s*tasks\.(I|A|qmin|lpb0|lpb1)\s*=\s*([0-9.eE+]+)\s*$', line)
            if m:
                out[m.group(1)] = float(m.group(2))
    out['file'] = os.path.basename(path)
    return out


def cado_plan(d, budget, threads, cp):
    """CADO polyselect effort that fits `budget` wall seconds at `threads` threads.
    cp: polyselect/sieve keys of CADO's params file (cado_params).
    Returns admin, admax, adrange, incr, nrkeep, ropteffort, the time split, and the
    defaults for comparison."""
    incr = int(cp.get('incr', 60))
    admin = int(cp.get('admin', 0))
    nrkeep_def = int(cp.get('nrkeep', 30))
    eff_def = float(cp.get('ropteffort', 5.0))
    adrange_def = int(cp.get('adrange', 5000))
    clients = max(1, threads // 2)           # CADO runs polyselect clients at 2 threads each
    ropt_ts = interp_log(ROPT_TS_PER_POLY, d)
    nrkeep = int(min(nrkeep_def, ROPT_SHARE * budget * threads / ropt_ts))
    eff = eff_def
    if nrkeep < ROPT_MIN_CANDIDATES:
        eff = max(0.5, eff_def * nrkeep / float(ROPT_MIN_CANDIDATES))
        nrkeep = ROPT_MIN_CANDIDATES
    ropt_secs = nrkeep * ropt_ts * (eff / eff_def) / threads
    sopt_secs = max(budget - CADO_OVERHEAD_SECS - ropt_secs, 0.5 * budget)
    nvals = max(2 * clients, int(sopt_secs * threads / interp_log(SOPT_TS_PER_AD, d)))
    # work units: at least 3 rounds over the clients (so a plateau can be seen and the
    # last round does not overshoot), never bigger than CADO's own adrange
    per_wu = max(1, min(adrange_def // incr, nvals // (3 * clients)))
    nvals = -(-nvals // per_wu) * per_wu
    return {'incr': incr, 'admin': admin, 'admax': admin + nvals * incr, 'adrange': per_wu * incr, 'clients': clients,
            'nvals': nvals, 'nrkeep': nrkeep, 'ropteffort': eff, 'sopt_secs': sopt_secs,
            'ropt_secs': ropt_secs, 'admax_default': cp.get('admax'), 'nrkeep_default': nrkeep_def,
            'ropteffort_default': eff_def, 'adrange_default': adrange_def}
# VRAM model, fitted to the suite's "device memory, steady state" lines
# (c110 0.58, c135 0.68, c143 0.91, c147 1.26, c183 4.43, c194 4.99, c220 6.73 GB):
# base(area) + 38 B per factor-base entry (pi(rlim) + pi(alim)).
VRAM_BASE_BY_AREA = {23: 0.45, 24: 0.5, 25: 0.6, 26: 0.83, 27: 1.14, 28: 2.5, 29: 4.0, 30: 4.1, 31: 4.2,
                     32: 4.7, 33: 5.5}


def vram_estimate_gb(p):
    J = p['J'] or 2 ** (p['logI'] - 1)
    area = p['logI'] + int(round(math.log2(J)))
    base = VRAM_BASE_BY_AREA.get(area, 6.0)
    entries = pi_approx(p['rlim']) + pi_approx(p['alim'])
    return base + 38e-9 * entries, entries


def matrix_estimate(p):
    """Matrix columns ~ 0.024-0.040 x (pi(2^lpbr) + pi(2^lpba)) (lafilter REPORT)."""
    s = pi_approx(2.0 ** p['lpbr']) + pi_approx(2.0 ** p['lpba'])
    return 0.03 * s


# ----------------------------------------------------------------------------
# Environment probing
# ----------------------------------------------------------------------------

def gpu_memory_mib():
    """(total, free) MiB of GPU 0 from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.free',
                              '--format=csv,noheader,nounits'], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()[0]
        t, f = [int(x) for x in out.split(',')]
        return t, f
    except Exception:
        return None, None


def gpu_name():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        return 'unknown GPU'


# ----------------------------------------------------------------------------
# GPU / host telemetry (sieve chunks, LA): clocks, temperature, power, throttle reasons
# ----------------------------------------------------------------------------

THROTTLE_BITS = ((0x1, 'gpu_idle'), (0x2, 'app_clocks'), (0x4, 'sw_power_cap'), (0x8, 'hw_slowdown'),
                 (0x10, 'sync_boost'), (0x20, 'sw_thermal'), (0x40, 'hw_thermal'),
                 (0x80, 'hw_power_brake'), (0x100, 'display_clocks'))
TELEM_COLS = ('elapsed_s', 'time', 'tag', 'sm_mhz', 'mem_mhz', 'temp_c', 'power_w', 'util_pct', 'mem_used_mib',
              'throttle_hex', 'throttle', 'load1', 'other_gpu_procs')
GPU_QUERY = 'clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active'


def decode_throttle(mask):
    """Names of the set bits of nvidia-smi's clocks_throttle_reasons.active (gpu_idle alone is not a throttle)."""
    if mask is None:
        return []
    return [name for bit, name in THROTTLE_BITS if mask & bit]


def _num(x, conv=float):
    try:
        return conv(x)
    except (TypeError, ValueError):
        return None      # '[N/A]', '[Not Supported]', ''


def parse_gpu_query(line):
    """One csv,noheader,nounits line of GPU_QUERY -> dict (None for fields nvidia-smi cannot report)."""
    f = [x.strip() for x in line.strip().split(',')]
    f += [''] * (7 - len(f))
    mask = None
    if f[6]:
        try:
            mask = int(f[6], 16) if f[6].lower().startswith('0x') else int(f[6])
        except ValueError:
            mask = None
    return {'sm_mhz': _num(f[0], int), 'mem_mhz': _num(f[1], int), 'temp_c': _num(f[2], int),
            'power_w': _num(f[3]), 'util_pct': _num(f[4], int), 'mem_used_mib': _num(f[5], int),
            'throttle_mask': mask, 'throttle': decode_throttle(mask)}


def parse_compute_apps(text):
    """csv,noheader,nounits lines 'pid, name, used_memory' -> [(pid, name, mib)]."""
    out = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) >= 2 and f[0].isdigit():
            out.append((int(f[0]), f[1], _num(f[2], int) if len(f) > 2 else None))
    return out


def descendant_pids(root=None):
    """pids of root's (default: this process's) descendants, from /proc/*/stat."""
    root = os.getpid() if root is None else root
    kids = {}
    try:
        for name in os.listdir('/proc'):
            if not name.isdigit():
                continue
            try:
                with open('/proc/%s/stat' % name) as f:
                    st = f.read()
                ppid = int(st[st.rindex(')') + 2:].split()[1])
            except Exception:
                continue
            kids.setdefault(ppid, []).append(int(name))
    except OSError:
        return set()
    seen, todo = set(), [root]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return seen


def other_gpu_procs(apps, mine):
    """Compute processes on the GPU that are neither us nor our descendants."""
    return [a for a in apps if a[0] != os.getpid() and a[0] not in mine]


def _smi(args):
    return subprocess.run(['nvidia-smi'] + args, capture_output=True, text=True, timeout=20).stdout


def gpu_mem_used_mib():
    try:
        return int(_smi(['--query-gpu=memory.used', '--format=csv,noheader,nounits']).strip().splitlines()[0])
    except Exception:
        return None


def gpu_sample():
    """One telemetry sample (GPU 0 + host load + foreign GPU processes), or None without nvidia-smi."""
    try:
        s = parse_gpu_query(_smi(['--query-gpu=' + GPU_QUERY, '--format=csv,noheader,nounits']).strip().splitlines()[0])
    except Exception:
        return None
    try:
        foreign = other_gpu_procs(parse_compute_apps(_smi(['--query-compute-apps=pid,process_name,used_memory',
                                                           '--format=csv,noheader,nounits'])), descendant_pids())
    except Exception:
        foreign = []
    try:
        s['load1'] = os.getloadavg()[0]
    except OSError:
        s['load1'] = None
    s['other_procs'] = foreign
    return s


def fmt_telem_short(s):
    if not s:
        return 'no GPU telemetry'
    thr = [t for t in s['throttle'] if t != 'gpu_idle']
    return 'GPU SM %s MHz, %s C, %s W, util %s%%%s, load1 %.1f%s' % (
        s['sm_mhz'], s['temp_c'], '%.0f' % s['power_w'] if s['power_w'] is not None else '?', s['util_pct'],
        ', throttle ' + '+'.join(thr) if thr else '', s['load1'] or 0.0,
        ', %d other GPU process(es)' % len(s['other_procs']) if s['other_procs'] else '')


class TelemetryAgg:
    """Min/mean/max of the samples taken while one step (a sieve chunk) ran."""

    def __init__(self):
        self.n = 0
        self.f = {k: [] for k in ('sm_mhz', 'mem_mhz', 'temp_c', 'power_w', 'util_pct', 'load1')}
        self.thr = {}
        self.others = {}

    def add(self, s):
        if not s:
            return
        self.n += 1
        for k, lst in self.f.items():
            if s.get(k) is not None:
                lst.append(s[k])
        for t in s['throttle']:
            if t != 'gpu_idle':
                self.thr[t] = self.thr.get(t, 0) + 1
        for pid, name, mib in s.get('other_procs', []):
            self.others[(pid, name)] = mib

    def rng(self, k, unit, fmt='%.0f'):
        v = self.f[k]
        u = ' ' + unit if unit else ''
        if not v:
            return '%s n/a' % k
        mean = sum(v) / len(v)
        if min(v) == max(v):
            return (fmt + '%s') % (v[0], u)
        return (fmt + '-' + fmt + '%s (mean ' + fmt + ')') % (min(v), max(v), u, mean)

    def summary(self):
        if not self.n:
            return 'no GPU telemetry samples'
        thr = ('throttle reasons seen: ' + ', '.join('%s %d%% of samples' % (t, round(100.0 * c / self.n))
                                                      for t, c in sorted(self.thr.items()))
               if self.thr else 'no clock throttling reported')
        oth = ('OTHER GPU processes: ' + ', '.join('%s (pid %d)' % (nm, pid) for (pid, nm) in sorted(self.others))
               if self.others else 'no other GPU processes')
        return ('%d sample%s: SM %s, mem %s, %s, power %s, util %s; %s; host load1 %s; %s'
                % (self.n, '' if self.n == 1 else 's', self.rng('sm_mhz', 'MHz'), self.rng('mem_mhz', 'MHz'), self.rng('temp_c', 'C'),
                   self.rng('power_w', 'W'), self.rng('util_pct', '%'), thr, self.rng('load1', '', '%.1f'), oth))


class Telemetry:
    """Appends samples to WORKDIR/telemetry.tsv (header on creation)."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def sample(self, tag):
        s = gpu_sample()
        self.record(tag, s)
        return s

    def record(self, tag, s):
        if not s:
            return
        row = [(time.monotonic_ns() - T0_NS) / 1e9, time.strftime('%Y-%m-%d %H:%M:%S'), tag, s['sm_mhz'], s['mem_mhz'],
               s['temp_c'], s['power_w'], s['util_pct'], s['mem_used_mib'],
               '0x%x' % s['throttle_mask'] if s['throttle_mask'] is not None else '', '+'.join(s['throttle']),
               '%.2f' % s['load1'] if s.get('load1') is not None else '',
               ';'.join('%s:%d' % (nm, pid) for pid, nm, _ in s.get('other_procs', []))]
        with self.lock:
            new = not os.path.exists(self.path)
            with open(self.path, 'a') as f:
                if new:
                    f.write('\t'.join(TELEM_COLS) + '\n')
                f.write('\t'.join('' if v is None else ('%.1f' % v if isinstance(v, float) else str(v))
                                  for v in row) + '\n')


def mem_available_bytes():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def mem_total_bytes():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------
# Child processes: own session, raw output to a log, parsed lines, heartbeats,
# clean stop on Ctrl-C.
# ----------------------------------------------------------------------------

def stop_procs(procs, term_wait=10.0, kill_wait=5.0):
    """Stop {key: Popen} (each its own session/process group): SIGTERM to the group, SIGKILL after
    term_wait seconds for what is still there, then verify.  Returns the pids whose process group is
    still alive afterwards (empty when everything is gone and reaped)."""
    def signal_all(sig):
        for p in procs.values():
            try:
                os.killpg(p.pid, sig)
            except Exception:
                pass

    def wait_all(secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            if all(p.poll() is not None for p in procs.values()):
                return
            time.sleep(0.05)

    signal_all(signal.SIGTERM)
    wait_all(term_wait)
    if any(p.poll() is None for p in procs.values()):
        signal_all(signal.SIGKILL)
        wait_all(kill_wait)
    alive = []
    for p in procs.values():
        if p.poll() is None:
            alive.append(p.pid)
            continue
        try:                       # the leader is reaped; is anything of its group left?
            os.killpg(p.pid, 0)
            alive.append(p.pid)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass
    return alive


class Interrupted(Exception):
    pass


class StageError(Exception):
    pass


STOP = threading.Event()
CHILDREN = set()
CHILDREN_LOCK = threading.Lock()
SIGNAL_COUNT = [0]


def on_signal(signum, frame):
    SIGNAL_COUNT[0] += 1
    STOP.set()
    if SIGNAL_COUNT[0] == 1:
        emit('signal %d received: stopping child processes cleanly (state is kept; rerun the same '
             'command to resume). A second Ctrl-C kills them.' % signum)
    else:
        emit('second signal: killing child processes now')
        with CHILDREN_LOCK:
            for p in list(CHILDREN):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass


def check_stop():
    if STOP.is_set():
        raise Interrupted()


class GpuLock:
    """Optional exclusive flock on a file for the lifetime of a GPU command;
    the descriptor is not inherited by the child (same effect as flock -o)."""

    def __init__(self, path, what):
        self.path, self.what, self.fd = path, what, None

    def __enter__(self):
        if not self.path:
            return self
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o666)
        waited, t0 = False, time.monotonic()
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waited:
                    emit('waiting for GPU lock %s (%s)' % (self.path, self.what))
                    waited = True
                if STOP.is_set():
                    os.close(self.fd)
                    self.fd = None
                    raise Interrupted()
                time.sleep(1)
        if waited:
            emit('GPU lock acquired after %s' % fmt_secs(time.monotonic() - t0))
        return self

    def __exit__(self, *a):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


def kill_by_cmdline(substr, sig=signal.SIGKILL):
    """Signal every process of ours whose command line contains substr."""
    me = os.getpid()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open('/proc/%s/cmdline' % d, 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
            if substr in cmd:
                os.kill(int(d), sig)
        except Exception:
            pass


RC_TIMEOUT, RC_POLL_STOP = -999, -998


def run_proc(cmd, cwd, raw_log, line_cb=None, heartbeat=None, hb_every=None, deadline=None,
             stop_sig=signal.SIGINT, stop_grace=180.0, extra_kill=None, poll=None, poll_every=1.0):
    """Run cmd in its own session; stdout+stderr go raw to raw_log and, split on
    \\r and \\n, to line_cb.  heartbeat() -> str|None is emitted every hb_every s.
    On STOP (Ctrl-C) the child's group gets stop_sig once, then SIGTERM/SIGKILL
    after stop_grace.  deadline (monotonic) kills the child (returns RC_TIMEOUT).
    poll() is called every poll_every s; a true return value stops the child the
    same way as the deadline and run_proc returns RC_POLL_STOP."""
    if hb_every is None:
        hb_every = HB_SECS[0]
    os.makedirs(os.path.dirname(raw_log), exist_ok=True)
    logf = open(raw_log, 'ab')
    logf.write(('\n### %s  cwd=%s\n### %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), cwd,
                                                  ' '.join(cmd))).encode())
    logf.flush()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True, bufsize=0)
    with CHILDREN_LOCK:
        CHILDREN.add(p)

    def reader():
        buf = b''
        fd = p.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            logf.write(chunk)
            logf.flush()
            buf += chunk
            parts = re.split(rb'[\r\n]', buf)
            buf = parts.pop()
            if line_cb:
                for part in parts:
                    if part.strip():
                        try:
                            line_cb(part.decode('utf-8', 'replace'))
                        except Exception as e:  # never let a parser kill the reader
                            emit('warning: output parser error: %r' % e)
        if buf.strip() and line_cb:
            try:
                line_cb(buf.decode('utf-8', 'replace'))
            except Exception:
                pass

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    last_hb = time.monotonic()
    stop_sent_at = None
    timed_out = polled_out = False
    last_poll = time.monotonic()
    try:
        while p.poll() is None:
            time.sleep(0.5)
            now = time.monotonic()
            if poll and not (timed_out or polled_out) and stop_sent_at is None and now - last_poll >= poll_every:
                last_poll = now
                try:
                    polled_out = bool(poll())
                except Exception as e:
                    emit('warning: poll error %r' % e)
                if polled_out:
                    deadline = now - 1
            if STOP.is_set() and stop_sent_at is None:
                stop_sent_at = now
                try:
                    os.killpg(p.pid, stop_sig)
                except Exception:
                    pass
                if extra_kill:
                    extra_kill()
            elif stop_sent_at is not None and now - stop_sent_at > stop_grace:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
            if deadline is not None and now > deadline and not timed_out:
                timed_out = True
                if not polled_out:
                    emit('time limit reached: stopping %s' % os.path.basename(cmd[0]))
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
                if extra_kill:
                    extra_kill()
                for _ in range(30):
                    if p.poll() is not None:
                        break
                    time.sleep(0.1)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
            if heartbeat and now - last_hb >= hb_every and stop_sent_at is None:
                last_hb = now
                try:
                    msg = heartbeat()
                except Exception as e:
                    msg = 'heartbeat error %r' % e
                if msg:
                    emit(msg)
    finally:
        th.join(timeout=30)
        try:
            p.stdout.close()
        except Exception:
            pass
        with CHILDREN_LOCK:
            CHILDREN.discard(p)
        logf.close()
    if polled_out:
        return RC_POLL_STOP
    if timed_out:
        return RC_TIMEOUT
    return p.returncode


# ----------------------------------------------------------------------------
# State (JSON, atomic replace)
# ----------------------------------------------------------------------------

class State:
    def __init__(self, path):
        self.path = path
        self.lock = threading.RLock()   # the filtering thread saves too
        self.d = {}
        if os.path.exists(path):
            with open(path) as f:
                self.d = json.load(f)

    def save(self):
        with self.lock:
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.d, f, indent=1, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)

    def add_time(self, stage, secs):
        with self.lock:
            st = self.d.setdefault('stage_times', {})
            st[stage] = st.get(stage, 0.0) + secs
            self.save()


# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------

class Tools:
    def __init__(self, args):
        self.args = args
        self.bench = os.path.join(REPO, 'bench', 'bench')
        self.fbgen_gpu = os.path.join(REPO, 'bench', 'fbgen_gpu')
        self.cado = os.path.join(CADO_DIR, 'cado-nfs.py')
        self.ropt = os.path.join(CADO_DIR, 'build', 'local', 'polyselect', 'polyselect_ropt')
        self.msieve = os.path.join(REPO, 'third_party', 'msieve', 'msieve')
        self.msieve_cuda = os.path.join(REPO, 'third_party', 'msieve-cuda', 'msieve')

    def have_cuda_la(self):
        return os.access(self.msieve_cuda, os.X_OK)

    def report(self):
        for name, path in (('bench (GPU siever)', self.bench), ('fbgen_gpu', self.fbgen_gpu),
                           ('CADO cado-nfs.py', self.cado), ('CADO polyselect_ropt', self.ropt),
                           ('msieve (CPU)', self.msieve),
                           ('msieve-cuda (GPU LA)', self.msieve_cuda)):
            emit('  %-24s %s %s' % (name, os.path.relpath(path, REPO),
                                    'ok' if os.access(path, os.X_OK) else 'MISSING'))

    def ensure_built(self, workdir):
        for target, path in (('bench', self.bench), ('fbgen_gpu', self.fbgen_gpu)):
            if os.access(path, os.X_OK):
                continue
            emit('building %s: make -C bench GPU_ARCH=native %s (log in workdir/logs/build.log)' % (target, target))
            rc = run_proc(['make', '-C', os.path.join(REPO, 'bench'), 'GPU_ARCH=native', target],
                          REPO, os.path.join(workdir, 'logs', 'build.log'), heartbeat=lambda: 'still building ...')
            check_stop()
            if rc != 0 or not os.access(path, os.X_OK):
                if target == 'bench':
                    raise StageError('could not build bench/bench (see logs/build.log)')
                emit('warning: fbgen_gpu not built; bench will generate the factor base in-process each chunk')
        for path, what in ((self.cado, 'CADO cado-nfs.py'), (self.ropt, 'CADO polyselect_ropt'),
                           (self.msieve, 'msieve')):
            if not os.access(path, os.X_OK):
                raise StageError('%s not found at %s; see oracle/EXTERNAL_TOOLS.md for the rebuild recipe'
                                 % (what, path))


# ----------------------------------------------------------------------------
# Polynomial handling
# ----------------------------------------------------------------------------

POLY_KEYS = re.compile(r'^(n|skew|c[0-9]|Y[01]):\s*(\S+)')


def parse_poly_file(path):
    poly, murphy = {}, None
    with open(path) as f:
        for line in f:
            m = POLY_KEYS.match(line.strip())
            if m:
                poly[m.group(1)] = m.group(2)
            m = re.match(r'#\s*MurphyE.*=\s*([0-9.eE+-]+)', line.strip())
            if m and murphy is None:
                murphy = float(m.group(1))
    return poly, murphy


def msieve_alg_coeffs(poly):
    """(coefficient strings A0..Ad for msieve.fb, flipped).  msieve's square-root phase stops with
    "cannot handle negative leading algebraic polynomial coefficient" (gnfs/sqrt/sqrt.c), and CADO's
    polynomial has a negative leading coefficient in some runs (1 of 32 default-budget end-to-end runs; 29% of the
    polynomials chosen with a small search budget at c100).  -f has the same
    roots mod every prime and the same number field, and F(a,b) only changes sign, so the algebraic
    coefficients are negated when A_d < 0 and R0/R1 are left alone."""
    deg = poly_degree(poly)
    cs = [int(poly.get('c%d' % i, '0')) for i in range(deg + 1)]
    if cs[deg] < 0:
        return [str(-c) for c in cs], True
    return [poly.get('c%d' % i, '0') for i in range(deg + 1)], False


def check_poly(poly, n):
    """Return an error string or None.  Checks n and F(-Y0, Y1) == 0 (mod n)."""
    if 'n' in poly and int(poly['n']) != n:
        return 'polynomial is for a different n'
    for k in ('Y0', 'Y1', 'skew'):
        if k not in poly:
            return 'polynomial lacks %s:' % k
    cs = {int(k[1:]): int(v) for k, v in poly.items() if re.fullmatch(r'c[0-9]', k)}
    if not cs:
        return 'polynomial lacks coefficients'
    deg = max(cs)
    y0, y1 = int(poly['Y0']), int(poly['Y1'])
    val = sum(c * pow(-y0, i, n) * pow(y1, deg - i, n) for i, c in cs.items()) % n
    if val != 0:
        return 'F(-Y0, Y1) != 0 (mod n): polynomial pair has no common root mod n'
    return None


def poly_degree(poly):
    return max(int(k[1:]) for k in poly if re.fullmatch(r'c[0-9]', k))


def parse_sizeopt_file(path):
    """Size-optimised candidates of a CADO stage-1 output (upload/<name>.polyselect1.A-B):
    [(exp_E, poly)].  Raw polynomials are commented out there; each uncommented block
    (n, Y0, Y1, c0..cd) is closed by '# exp_E x, lognorm y, skew z, ...'.  Lower exp_E is better."""
    out, cur = [], {}
    try:
        f = open(path, errors='replace')
    except OSError:
        return out
    with f:
        for line in f:
            s = line.strip()
            m = POLY_KEYS.match(s)
            if m:
                cur[m.group(1)] = m.group(2)
                continue
            m = re.match(r'#\s*exp_E\s+([0-9.]+)(?:.*skew\s+([0-9.]+))?', s)
            if m and 'Y1' in cur and 'c0' in cur:
                if m.group(2):
                    cur['skew'] = m.group(2)
                out.append((float(m.group(1)), cur))
                cur = {}
    return out


def parse_ropt_output(path):
    """Root-optimised polynomials in a polyselect_ropt output (CADO's upload/*.polyselect2.opt_*
    or our own run): [(MurphyE, poly)].  Each '### root-optimized polynomial k ###' block is
    n, Y0, Y1, c*, skew, closed by '# side 1 MurphyE(...)=x'."""
    out, cur, inside = [], {}, False
    try:
        f = open(path, errors='replace')
    except OSError:
        return out
    with f:
        for line in f:
            s = line.strip()
            if s.startswith('### root-optimized polynomial'):
                cur, inside = {}, True
                continue
            if not inside:
                continue
            m = POLY_KEYS.match(s)
            if m:
                cur[m.group(1)] = m.group(2)
                continue
            m = re.match(r'#\s*side \d+ MurphyE\(.*\)\s*=\s*([0-9.eE+-]+)', s)
            if m and 'skew' in cur and 'Y1' in cur:
                out.append((float(m.group(1)), cur))
                cur, inside = {}, False
    return out


def write_ropt_input(cands, path):
    """CADO's polyselect2.raw_* format: n, c0..cd, Y0, Y1, '# exp_E x', blank line."""
    with open(path, 'w') as f:
        for e, p in cands:
            ks = ['n'] + sorted((k for k in p if re.fullmatch(r'c[0-9]', k)), key=lambda k: int(k[1:])) + ['Y0', 'Y1']
            f.write(''.join('%s: %s\n' % (k, p[k]) for k in ks) + '# exp_E %.2f\n\n' % e)


def best_sizeopt(files, k):
    """The k best distinct size-optimised candidates (lowest exp_E) over CADO stage-1 files."""
    seen, cands = set(), []
    for fn in files:
        for e, p in parse_sizeopt_file(fn):
            key = (p.get('Y0'), p.get('Y1'), p.get('c0'))
            if key not in seen:
                seen.add(key)
                cands.append((e, p))
    cands.sort(key=lambda t: t[0])
    return cands[:k]


def ropt_batch_size(k, total, threads):
    """Candidates in the root-opt batch that starts at index k: `threads` first, then 2 x threads."""
    n = max(1, threads) if k == 0 else 2 * max(1, threads)
    return min(n, total - k)


def ropt_skip(now, budget_end, rate, n, slack):
    """True when a batch of n candidates, at `rate` wall seconds per candidate (None = unknown), would end more
    than `slack` seconds past budget_end; also when the budget is already spent."""
    if now >= budget_end:
        return True
    return rate is not None and now + rate * n > budget_end + slack


# ----------------------------------------------------------------------------
# The NFS run for one composite
# ----------------------------------------------------------------------------

class NFSRun:
    def __init__(self, n, workdir, args, tools):
        self.n = n
        self.d = ndigits(n)
        self.workdir = os.path.abspath(workdir)
        self.args = args
        self.tools = tools
        self.logs = os.path.join(self.workdir, 'logs')
        os.makedirs(self.logs, exist_ok=True)
        self.state = State(os.path.join(self.workdir, 'state.json'))
        if self.state.d.get('N') not in (None, str(n)):
            raise StageError('workdir %s belongs to another number (N=%s...)' %
                             (self.workdir, self.state.d['N'][:20]))
        self.state.d['N'] = str(n)
        self.state.save()
        self.threads = args.threads
        self.telem = Telemetry(os.path.join(self.workdir, 'telemetry.tsv'))
        self._filt = None
        self._nc1_mon = None

    # -- helpers ----------------------------------------------------------

    def path(self, *p):
        return os.path.join(self.workdir, *p)

    def stage(self, key, title, fn):
        banner('stage %s: start' % title)
        t0 = time.monotonic()
        try:
            return fn()
        finally:
            dt = time.monotonic() - t0
            self.state.add_time(key, dt)
            banner('stage %s: %s after %s' % (title, 'stopped' if STOP.is_set() else 'done', fmt_secs(dt)))

    def gpu_lock(self, what):
        return GpuLock(self.args.gpu_lock, what)

    # -- (b) polynomial selection --------------------------------------------

    def polyselect(self):
        st = self.state.d
        if st.get('poly'):
            emit('reusing polynomial from %s (Murphy E %s, source: %s)' %
                 (os.path.relpath(self.path('nfs.poly')), st.get('murphy'), st.get('poly_source')))
            return
        if self.args.poly_from:
            poly, murphy = parse_poly_file(self.args.poly_from)
            err = check_poly(poly, self.n)
            if err:
                raise StageError('--poly-from %s: %s' % (self.args.poly_from, err))
            poly['n'] = str(self.n)
            self._save_poly(poly, murphy, '--poly-from ' + self.args.poly_from)
            emit('polynomial taken from %s (degree %d, Murphy E %s); polyselect skipped' %
                 (self.args.poly_from, poly_degree(poly), murphy))
            return
        gpu_la = (not self.args.no_gpu_la) and self.tools.have_cuda_la()
        budget, why = polyselect_budget(self.d, self.threads, gpu_la, self.args.oversieve,
                                        self.args.target_rels, self.args.polyselect_budget)
        emit('budget: ' + why)
        t0 = time.monotonic()
        poly = murphy = None
        for attempt in (1, 2):
            poly, murphy, how = self._run_cado(budget if attempt == 1 else max(POLY_FLOOR_SECS, budget / 2))
            if poly:
                break
            if attempt == 1:
                emit('CADO gave no size-optimised candidate; retrying once with half the budget')
        if not poly:
            raise StageError('CADO polyselect produced no polynomial (see logs/polyselect.*)')
        err = check_poly(poly, self.n)
        if err:
            raise StageError('CADO polynomial failed the check: ' + err)
        spent = time.monotonic() - t0
        self._save_poly(poly, murphy, 'CADO polyselect, budget %s, %s' % (fmt_secs(budget), how))
        basis = ('set by --polyselect-budget' if self.args.polyselect_budget else
                 'the floor' if 'floor' in why else '%.0f%% of the projected total' % (100 * POLY_FRACTION))
        self.state.d['poly_budget'] = {'budget': budget, 'spent': spent, 'stop': how, 'basis': basis}
        self.poly_ran = True
        self.state.save()
        emit('polynomial: degree %d, skew %s, Murphy E %s (CADO normalisation); F(-Y0,Y1) = 0 mod N checked'
             % (poly_degree(poly), poly['skew'], murphy))
        emit('polyselect used %s of its %s budget (%s)' % (fmt_secs(spent), fmt_secs(budget), how))

    def _save_poly(self, poly, murphy, source):
        with open(self.path('nfs.poly'), 'w') as f:
            if murphy is not None:
                f.write('# MurphyE = %s\n' % murphy)
            for k in ['n', 'skew'] + sorted(k for k in poly if k.startswith('c')) + ['Y0', 'Y1']:
                f.write('%s: %s\n' % (k, poly[k]))
        self.state.d['poly'] = poly
        self.state.d['murphy'] = murphy
        self.state.d['poly_source'] = source
        self.state.save()

    def _run_cado(self, budget):
        """CADO stage 1 + size optimisation under cado-nfs.py, stopped at its end, at the
        budget's size-opt share, or on a plateau; then our own polyselect_ropt on the best
        size-optimised candidates.  Returns (poly, MurphyE, how-it-stopped)."""
        cp = cado_params(self.d)
        plan = cado_plan(self.d, budget, self.threads, cp)
        cdir = self.path('cado')
        if os.path.exists(cdir):
            shutil.rmtree(cdir)
        extra = ['tasks.polyselect.admin=%d' % plan['admin'], 'tasks.polyselect.admax=%d' % plan['admax'],
                 'tasks.polyselect.adrange=%d' % plan['adrange'], 'tasks.polyselect.nrkeep=%d' % plan['nrkeep']]
        emit('CADO polyselect (%s, degree %s, -t %d): admax %d (default %s), adrange %d (default %d), incr %d, '
             '%d leading coefficients; root-opt %d candidates (default %d) at ropteffort %g (default %g)'
             % (cp.get('file'), int(cp.get('degree', 0)) or '?', self.threads, plan['admax'],
                '%g' % plan['admax_default'] if plan['admax_default'] else '?', plan['adrange'],
                plan['adrange_default'], plan['incr'], plan['nvals'], plan['nrkeep'], plan['nrkeep_default'],
                plan['ropteffort'], plan['ropteffort_default']))
        emit('  time split: ~%s size-opt, ~%s root-opt, ~%.0f s CADO overhead; early stop after %d%% of the '
             'budget if the mean exp_E of the root-opt pool gains < %.2f over the last %d%% of the elapsed time '
             '(>= 2 rounds of work units)'
             % (fmt_secs(plan['sopt_secs']), fmt_secs(plan['ropt_secs']), CADO_OVERHEAD_SECS,
                100 * EARLY_STOP_MIN, EARLY_STOP_EPS, 100 * EARLY_STOP_WINDOW))
        t0 = time.monotonic()
        log = os.path.join(self.logs, 'polyselect.cado.log')
        mon = CadoMonitor(cdir, log, t0, budget, plan)
        rc = run_proc(['nice', '-n', '10', self.tools.cado, '-t', str(self.threads), '--workdir', cdir,
                       str(self.n)] + extra, self.workdir, log,
                      heartbeat=mon.heartbeat, hb_every=HB_SECS[0], poll=mon.poll, poll_every=1.0,
                      deadline=t0 + max(2 * budget, budget + 120),
                      stop_sig=signal.SIGTERM, stop_grace=10, extra_kill=lambda: kill_by_cmdline(cdir + '/'))
        # CADO leaves daemonised clients (which ignore SIGTERM) behind on every path
        kill_by_cmdline(cdir + '/')
        check_stop()
        how = mon.stop_reason or ('time limit' if rc == RC_TIMEOUT else 'CADO exited (rc %s)' % rc)
        files = mon.sizeopt_files()
        cands = best_sizeopt(files, plan['nrkeep'])
        emit('size-opt stopped after %s (%s): %d work units, %d leading coefficients, best exp_E %s; '
             'root-optimising the best %d'
             % (fmt_secs(time.monotonic() - t0), how, len(files), mon.ad_values(files),
                '%.2f' % cands[0][0] if cands else '--', len(cands)))
        if not cands:
            return None, None, how
        poly, murphy, ropt_note = self._root_opt(cands, plan, cp, t0 + budget, budget)
        return poly, murphy, '%s; %s' % (how, ropt_note)

    def _root_opt(self, cands, plan, cp, budget_end, budget):
        """polyselect_ropt on the candidates, best exp_E first.  Batches: the first holds `threads`
        candidates, later ones 2 x threads; a later batch is skipped when the observed rate says it would end
        past the budget (plus a small slack).  Hard limit: a batch still running ROPT_GRACE_FRAC of the budget
        (>= ROPT_GRACE_MIN s) past it is killed once at least one root-optimised polynomial exists (this
        run's, or a block already printed by the batch itself: polyselect_ropt flushes one block per
        candidate as it finishes, so a killed batch keeps its finished candidates).  Until a polynomial
        exists nothing is killed."""
        area = 2.0 ** (cp['A'] if 'A' in cp else 2 * cp.get('I', 12) - 1) * cp.get('qmin', 1e6)
        bf, bg = 2.0 ** cp.get('lpb1', 27), 2.0 ** cp.get('lpb0', 26)
        total = budget
        grace = max(ROPT_GRACE_MIN, ROPT_GRACE_FRAC * total)
        best, done, t0, k, rate, note = None, 0, time.monotonic(), 0, None, None
        pin = []
        if not getattr(self.args, 'no_ropt_pin', False):
            cpus, why = ropt_pin_cpus(self.threads)
            if cpus and shutil.which('taskset'):
                pin = ['taskset', '-c', cpus]
                emit('root-opt pinned to %s %s (--no-ropt-pin to disable)' % (why, cpus))
            elif cpus:
                emit('root-opt not pinned: taskset not found')
        while k < len(cands):
            n = ropt_batch_size(k, len(cands), self.threads)
            if best and ropt_skip(time.monotonic(), budget_end, rate, n, 0.05 * total):
                note = ('root-opt tail skipped: %d of %d candidates (exp_E >= %.2f) left at the budget'
                        % (len(cands) - k, len(cands), cands[k][0]))
                break
            inp = self.path('cado', 'ropt.in.%d' % k)
            out = os.path.join(self.logs, 'polyselect.ropt.%d.log' % k)
            if os.path.exists(out):
                os.remove(out)
            write_ropt_input(cands[k:k + n], inp)
            tb = time.monotonic()
            hard_end = budget_end + grace

            def late(out=out, hard_end=hard_end, have=best is not None):
                return time.monotonic() > hard_end and (have or bool(parse_ropt_output(out)))
            rc = run_proc(pin + [self.tools.ropt, '-t', str(self.threads), '-inputpolys', inp, '-ropteffort',
                           '%g' % plan['ropteffort'], '-area', '%.1f' % area, '-Bf', '%.1f' % bf, '-Bg', '%.1f' % bg],
                          self.workdir, out, stop_sig=signal.SIGTERM, stop_grace=5, poll=late, poll_every=1.0)
            check_stop()
            res = parse_ropt_output(out)
            for e, p in res:
                if best is None or e > best[0]:
                    best = (e, p)
            if rc == RC_POLL_STOP:
                got = len(res)
                note = ('root-opt batch of %d killed %.0f s past the budget (hard limit); %d of %d candidates '
                        'done' % (n, time.monotonic() - budget_end, k + got, len(cands)))
                done = k + got
                break
            done = min(len(cands), k + n)
            dt = (time.monotonic() - tb) / n
            rate = dt if rate is None else 0.5 * rate + 0.5 * dt      # wall seconds per candidate, recent batches
            k += n
        if note is None:
            note = 'root-opt of all %d candidates' % len(cands)
        if best is None:
            return None, None, note
        emit('root-opt: %d candidates in %s at ropteffort %g, best Murphy E %.4g'
             % (done, fmt_secs(time.monotonic() - t0), plan['ropteffort'], best[0]))
        poly = dict(best[1])
        poly['n'] = str(self.n)
        return poly, best[0], note

    # -- (c) parameters -------------------------------------------------------

    def choose_params(self):
        st = self.state.d
        if st.get('params'):
            p = st['params']
            emit('reusing parameters from state (row c%d)' % p['d'])
        else:
            p = select_row(self.d)
            if self.args.target_rels:
                p['target'] = int(self.args.target_rels)
                p['source'] += '; target overridden by --target-rels'
            st['params'] = p
            self.state.save()
        describe_params(p, self.d)
        check_vram(p, fatal=True)
        self.write_job(p)
        self.write_msieve_inputs(p)

    def write_job(self, p):
        poly = self.state.d['poly']
        deg = poly_degree(poly)
        lines = ['# gpunfs.py job: N (%d digits), parameter row c%d' % (self.d, p['d']),
                 '# source: %s' % p['source'],
                 '# polynomial: %s, Murphy E %s' % (self.state.d.get('poly_source'), self.state.d.get('murphy')),
                 '# geometry: logI %d, J %s, region %d; special-q side 1 (algebraic) from %d'
                 % (p['logI'], p['J'] or 'default 2^(logI-1)', p['region'], p['qmin']),
                 '# CADO lambdas: %s / %s (passed as --lambda0/--lambda1 when set)' % (p['lambda0'], p['lambda1']),
                 '# relation target (raw, first msieve -nc1 success expected): %d' % p['target'],
                 'n: %d' % self.n, 'skew: %s' % poly['skew']]
        for i in range(deg + 1):
            lines.append('c%d: %s' % (i, poly.get('c%d' % i, '0')))
        lines += ['Y0: %s' % poly['Y0'], 'Y1: %s' % poly['Y1'], '',
                  'rlim: %d' % p['rlim'], 'alim: %d' % p['alim'],
                  'lpbr: %d' % p['lpbr'], 'lpba: %d' % p['lpba'],
                  'mfbr: %d' % p['mfbr'], 'mfba: %d' % p['mfba'],
                  # GGNFS-unit lambdas (mfb / log2(lim)); bench reports them only
                  'rlambda: %.2f' % (p['mfbr'] / math.log2(p['rlim']) + 0.05),
                  'alambda: %.2f' % (p['mfba'] / math.log2(p['alim']) + 0.05)]
        with open(self.path('nfs.job'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        emit('wrote %s' % os.path.relpath(self.path('nfs.job')))

    def write_msieve_inputs(self, p):
        """msieve.fb + worktodo.ini, the same content job_to_msieve.sh writes, except that the
        algebraic polynomial is written with a positive leading coefficient (see msieve_alg_coeffs)."""
        poly = self.state.d['poly']
        deg = poly_degree(poly)
        fb = ['N %d' % self.n, 'SKEW %s' % poly['skew'], 'R0 %s' % poly['Y0'], 'R1 %s' % poly['Y1']]
        coeffs, flipped = msieve_alg_coeffs(poly)
        fb += ['A%d %s' % (i, c) for i, c in enumerate(coeffs)]
        if flipped:
            emit('msieve.fb: leading algebraic coefficient A%d = %s is negative and msieve\'s square root refuses that; '
                 'writing A0..A%d negated (same number field, R0/R1 unchanged)' % (deg, poly['c%d' % deg], deg))
        fb += ['FRMAX %d' % p['rlim'], 'FAMAX %d' % p['alim'],
               'SRLPMAX %d' % (2 ** p['lpbr']), 'SALPMAX %d' % (2 ** p['lpba'])]
        with open(self.path('msieve.fb'), 'w') as f:
            f.write('\n'.join(fb) + '\n')
        with open(self.path('worktodo.ini'), 'w') as f:
            f.write('%d\n' % self.n)

    # -- (d)+(e) sieving with interleaved filtering -------------------------------

    def bench_cmd(self, p, qa, qb, chunk):
        cmd = [self.tools.bench, '--pipeline', '--cofactor', '--poly', self.path('nfs.job'),
               '--logI', str(p['logI']), '--maxbits', str(p['logI']), '--sq-side', '1']
        if p['J']:
            cmd += ['--J', str(p['J'])]
        if p['region'] != 14:
            cmd += ['--region', str(p['region'])]
        if p['lambda0'] is not None:
            cmd += ['--lambda0', str(p['lambda0']), '--lambda1', str(p['lambda1'])]
        if os.path.exists(self.path('alg.roots1')):
            cmd += ['--fb1', self.path('alg.roots1')]
        cmd += ['--qrange', '%d:%d' % (qa, qb), '--relations', chunk,
                '--log', chunk + '.runlog', '--log-every', '30']
        return cmd

    def build_fb_cache(self, p):
        fb = self.path('alg.roots1')
        if os.path.exists(fb) or not os.access(self.tools.fbgen_gpu, os.X_OK):
            return
        emit('generating the algebraic factor base once (fbgen_gpu, alim %d, maxbits %d) -> alg.roots1'
             % (p['alim'], p['logI']))
        t0 = time.monotonic()
        with self.gpu_lock('fbgen_gpu'):
            rc = run_proc([self.tools.fbgen_gpu, '--poly', self.path('nfs.job'), '--alim', str(p['alim']),
                           '--maxbits', str(p['logI']), '--out', fb], self.workdir,
                          os.path.join(self.logs, 'fbgen_gpu.log'),
                          heartbeat=lambda: 'fbgen_gpu still running (%s)' % fmt_secs(time.monotonic() - t0))
        check_stop()
        if rc != 0 or not os.path.exists(fb):
            emit('warning: fbgen_gpu failed (rc %s); bench will generate the factor base in-process' % rc)
            if os.path.exists(fb):
                os.remove(fb)
        else:
            emit('factor base cache: %s in %s' % (fmt_count(os.path.getsize(fb)) + 'B', fmt_secs(time.monotonic() - t0)))

    def disk_check(self, p, fatal):
        ss = self.state.d.get('sieve', {})
        cum = ss.get('cum_rels', 0)
        goal = p['target'] * (1 + self.args.oversieve / 100.0)
        need = max(0, goal - cum) * BYTES_PER_REL * MSIEVE_DISK_FACTOR
        free = shutil.disk_usage(self.workdir if os.path.exists(self.workdir) else '.').free
        emit('disk: projected need %sB more (%s relations x %d B x %.1f for msieve files), free %sB'
             % (fmt_count(need), fmt_count(max(0, goal - cum)), BYTES_PER_REL, MSIEVE_DISK_FACTOR, fmt_count(free)))
        if need > free:
            msg = 'not enough free disk space for the projected relation and msieve files'
            if fatal:
                raise StageError(msg)
            emit('WARNING: ' + msg)

    def sieve_and_filter(self):
        p = self.state.d['params']
        ss = self.state.d.setdefault('sieve', {'next_q': p['qmin'], 'cum_rels': 0, 'chunks': [],
                                               'current': None, 'append': None, 'sieve_secs': 0.0})
        fs = self.state.d.setdefault('filter', {'attempts': [], 'next_at': int(0.9 * p['target']),
                                                'success_at': None, 'goal': None, 'final_ok': False})
        self.state.save()
        if fs.get('final_ok'):
            emit('filtering already succeeded on %s raw relations; skipping to linear algebra'
                 % fmt_count(ss['cum_rels']))
            return
        self.disk_check(p, fatal=True)
        mem = mem_total_bytes()
        if mem and p['target'] * 1.1 * NC1_BYTES_PER_REL > 0.9 * mem:
            emit('WARNING: msieve -nc1 may need %sB of RAM (%d B per raw relation), more than this host has; '
                 'consider filter_mem_mb' % (fmt_count(p['target'] * 1.1 * NC1_BYTES_PER_REL), NC1_BYTES_PER_REL))
        self.build_fb_cache(p)
        self.recover_append()
        dat = self.path('msieve.dat')
        if not os.path.exists(dat):
            open(dat, 'a').close()
        chunk_secs = self.args.chunk_secs or min(1200.0, max(60.0, interp_log(SIEVE_US_PER_REL, self.d)
                                                             * 1e-6 * p['target'] / 12))
        emit('sieving: special-q side 1 from q=%d, chunks of ~%s, target %s raw relations; first msieve '
             '-nc1 at %s (0.90 x target), oversieve %.1f%% after the first success'
             % (ss['next_q'], fmt_secs(chunk_secs), fmt_count(p['target']), fmt_count(fs['next_at']),
                self.args.oversieve))
        if ss['cum_rels']:
            emit('resuming: %s raw relations already in msieve.dat from %d chunks, next q %d'
                 % (fmt_count(ss['cum_rels']), len(ss['chunks']), ss['next_q']))
        self._filt = None
        try:
            self._sieve_loop(p, ss, fs, chunk_secs)
        finally:
            if self._filt is not None and self._filt.is_alive():
                emit('waiting for the msieve -nc1 attempt to stop')
                self._filt.join(120)

    def _sieve_loop(self, p, ss, fs, chunk_secs):
        filt = None
        session_t0 = time.monotonic()
        session_rels0 = ss['cum_rels']
        while True:
            check_stop()
            cum = ss['cum_rels']
            if fs['success_at'] is not None and cum >= fs['goal'] and filt is None:
                # final, synchronous filtering on everything sieved so far
                res = self.run_nc1(final=True)
                self.handle_filter_result(res, cum, final=True)
                if fs['final_ok']:
                    return
                continue
            if filt is None and fs['success_at'] is None and cum >= fs['next_at']:
                filt = self._filt = FilterJob(self, cum)
                filt.start()
            # one chunk of special-q (resumes an interrupted one)
            chunk = self.sieve_chunk(p, chunk_secs, filt is not None)
            # the cumulative line comes at once, before any wait for -nc1: the chunk is only appended to
            # msieve.dat after a running -nc1 has finished reading it
            self.emit_cumulative(p, ss, fs, session_t0, session_rels0, chunk['rels'])
            if filt is not None:
                if filt.is_alive():
                    idle0 = time.monotonic()
                    mon = self._nc1_mon
                    if mon is not None:
                        mon.idle_since = idle0
                    emit('sieving idle: chunk done, waiting for the msieve -nc1 attempt on %s relations to finish'
                         % fmt_count(filt.cum))
                    while filt.is_alive():
                        filt.join(1.0)
                    emit('sieving was idle for %s waiting for the msieve -nc1 attempt' % fmt_secs(time.monotonic() - idle0))
                check_stop()
                had_goal = fs['goal']
                self.handle_filter_result(filt.result, filt.cum, final=False)
                filt = self._filt = None
                if fs['goal'] != had_goal:
                    self.emit_cumulative(p, ss, fs, session_t0, session_rels0, chunk['rels'])
            self.append_chunk(chunk)

    def emit_cumulative(self, p, ss, fs, session_t0, session_rels0, pending=0):
        """Cumulative relations line; pending = relations of a finished chunk not yet appended."""
        cum = ss['cum_rels'] + pending
        done = cum - session_rels0
        el = time.monotonic() - session_t0
        goal = fs['goal'] if fs['success_at'] is not None else p['target']
        rate = done / el if el > 0 else 0
        eta = (goal - cum) / rate if rate > 0 and goal > cum else 0
        emit('  cumulative %s / %s raw relations (%.1f%% of %s), session rate %s rel/s, ETA %s'
             % (fmt_count(cum), fmt_count(goal), 100.0 * cum / goal,
                'oversieve goal' if fs['success_at'] is not None else 'target',
                fmt_count(rate), fmt_secs(eta) if eta else
                ('-- (filtering decides)' if fs['success_at'] is None else 'reached')))

    def recover_append(self):
        ss = self.state.d['sieve']
        ap = ss.get('append')
        if not ap:
            return
        dat = self.path('msieve.dat')
        emit('recovering an interrupted append of %s: truncating msieve.dat to %d bytes and re-appending'
             % (os.path.basename(ap['file']), ap['size_before']))
        with open(dat, 'r+b') as f:
            f.truncate(ap['size_before'])
        self._do_append(ap)

    def sieve_chunk(self, p, chunk_secs, filter_running):
        """Run (or resume) one chunk; returns the chunk record (not yet appended)."""
        ss = self.state.d['sieve']
        fs = self.state.d['filter']
        cur = ss.get('current')
        if cur is None:
            qa = ss['next_q']
            width = self.chunk_width(p, qa, chunk_secs)
            qb = qa + width - 1
            chunk = self.path('chunks', 'q%d-%d.rels' % (qa, qb))
            os.makedirs(self.path('chunks'), exist_ok=True)
            cur = {'qa': qa, 'qb': qb, 'file': chunk, 'cmd': self.bench_cmd(p, qa, qb, chunk), 'secs': 0.0}
            ss['current'] = cur
            self.state.save()
            emit('sieve chunk q=[%d, %d] (width %d)%s' % (qa, qb, width,
                 ', msieve -nc1 running alongside' if filter_running else ''))
        else:
            emit('resuming sieve chunk q=[%d, %d] with the identical bench command (bench resumes its .part)'
                 % (cur['qa'], cur['qb']))
        chunk = cur['file']
        mon = BenchMonitor(chunk + '.runlog', cur, self.telem, lambda: 'sieve q=%d-%d%s' % (
            cur['qa'], cur['qb'], '+nc1' if self._filt is not None and self._filt.is_alive() else ''))
        t0 = time.monotonic()
        attempts = 0
        while not os.path.exists(chunk):
            attempts += 1
            with self.gpu_lock('bench chunk'):
                rc = run_proc(cur['cmd'], self.workdir, os.path.join(self.logs, 'sieve.q%d-%d.out' % (cur['qa'], cur['qb'])),
                              line_cb=mon.line, heartbeat=mon.heartbeat, hb_every=HB_SECS[0],
                              poll=mon.poll, poll_every=1.0,
                              stop_sig=signal.SIGINT, stop_grace=300)
            check_stop()
            if os.path.exists(chunk):
                break
            if rc == 3:
                raise StageError('bench exit 3: a q-lattice norm does not fit this build (rebuild with a wider '
                                 'BN_LIMBS, RUNBOOK "Current hard size limits")')
            if rc == 5:
                raise StageError('bench exit 5 (degraded band: bucket overflow / PIPE_K); see the chunk log')
            if attempts >= 3:
                raise StageError('bench failed on chunk q=[%d,%d] (rc %s, see logs/sieve.q%d-%d.out)'
                                 % (cur['qa'], cur['qb'], rc, cur['qa'], cur['qb']))
            emit('warning: bench rc %s without a finished chunk file; rerunning (it resumes from its checkpoint)' % rc)
        dt = time.monotonic() - t0
        cur['secs'] = cur.get('secs', 0.0) + dt
        rels = count_lines(chunk)
        cur['rels'] = rels
        self.state.d['sieve']['sieve_secs'] = self.state.d['sieve'].get('sieve_secs', 0.0) + dt
        self.state.save()
        emit('chunk q=[%d, %d]: %s relations in %s (%s rel/s, %.1f rel per unit q)%s'
             % (cur['qa'], cur['qb'], fmt_count(rels), fmt_secs(cur['secs']), fmt_count(rels / max(cur['secs'], 1e-9)),
                rels / (cur['qb'] - cur['qa'] + 1), mon.summary()))
        emit('  chunk telemetry: ' + mon.agg.summary())
        return cur

    def chunk_width(self, p, qa, chunk_secs):
        ss = self.state.d['sieve']
        fs = self.state.d['filter']
        recent = [c for c in ss['chunks'][-3:] if c.get('secs', 0) > 0]
        if not recent:
            # first chunk: about chunk_secs/2 at the projected ms per special-q
            pairs = 0.5 * chunk_secs * 1000.0 / interp_log(SIEVE_MS_PER_Q, self.d)
            return max(1000, int(pairs * math.log(qa)))
        secs = sum(c['secs'] for c in recent)
        span = sum(c['qb'] - c['qa'] + 1 for c in recent)
        rels = sum(c['rels'] for c in recent)
        width = chunk_secs * span / secs
        # near the filtering point keep chunks to ~5% of the target, so a
        # successful filter does not leave a large chunk of surplus in flight
        if rels > 0:
            # do not run far past the next decision point (filter attempt or
            # oversieve goal); near it keep chunks to ~the oversieve amount so a
            # successful filter does not leave a large surplus in flight
            small = max(0.05, 1.15 * self.args.oversieve / 100.0) * p['target']
            nxt = fs['goal'] if fs['success_at'] is not None else fs['next_at']
            width = min(width, max(1.05 * (nxt - ss['cum_rels']), small) * span / rels)
        last = recent[-1]['qb'] - recent[-1]['qa'] + 1
        width = min(max(width, 0.25 * last), 4 * last)
        return max(1000, int(width))

    def append_chunk(self, cur):
        ss = self.state.d['sieve']
        ap = dict(cur)
        ap['size_before'] = os.path.getsize(self.path('msieve.dat'))
        ss['append'] = ap
        self.state.save()
        self._do_append(ap)

    def _do_append(self, ap):
        ss = self.state.d['sieve']
        with open(self.path('msieve.dat'), 'ab') as out, open(ap['file'], 'rb') as inp:
            shutil.copyfileobj(inp, out, 1 << 22)
            out.flush()
            os.fsync(out.fileno())
        ss['cum_rels'] += ap['rels']
        ss['next_q'] = ap['qb'] + 1
        ss['chunks'].append({k: ap[k] for k in ('qa', 'qb', 'rels', 'secs')})
        ss['current'] = None
        ss['append'] = None
        self.state.save()
        try:
            os.remove(ap['file'])
        except FileNotFoundError:
            pass
        if os.path.exists(ap['file'] + '.runlog'):
            shutil.move(ap['file'] + '.runlog', os.path.join(self.logs, os.path.basename(ap['file']) + '.runlog'))

    def run_nc1(self, final):
        """One msieve -nc1 attempt on msieve.dat.  Returns a dict with 'status'
        ok | more | error, and the parsed figures."""
        fs = self.state.d['filter']
        k = len(fs['attempts']) + 1
        for f in glob.glob(self.path('msieve.dat.*')):
            os.remove(f)
        logp = self.path('msieve.log')
        off = os.path.getsize(logp) if os.path.exists(logp) else 0
        emit('msieve -nc1 attempt %d on %s raw relations%s' % (k, fmt_count(self.state.d['sieve']['cum_rels']),
                                                               ' (final, after oversieving)' if final else ''))
        t0 = time.monotonic()
        mon = MsieveLogMonitor(logp, off, 'nc1')
        if final:
            mon.idle_since = t0      # synchronous: the sieve does not run meanwhile
        self._nc1_mon = mon
        rc = run_proc([self.tools.msieve, '-s', 'msieve.dat', '-l', 'msieve.log', '-nf', 'msieve.fb',
                       '-t', str(self.threads), '-v', '-nc1'], self.workdir,
                      os.path.join(self.logs, 'nc1.%d.out' % k), heartbeat=mon.heartbeat, hb_every=HB_SECS[0],
                      stop_sig=signal.SIGINT, stop_grace=20)
        self._nc1_mon = None
        dt = time.monotonic() - t0
        self.state.add_time('filter', dt)
        if STOP.is_set():
            return {'status': 'stopped'}
        text = read_from(logp, off)
        shutil.copy(logp, os.path.join(self.logs, 'msieve.log.copy')) if os.path.exists(logp) else None
        r = parse_nc1(text)
        r['secs'] = dt
        r['rc'] = rc
        if r.get('cycles') is not None and r['cycles'] >= r['need'] and os.path.exists(self.path('msieve.dat.cyc')):
            r['status'] = 'ok'
        elif r.get('wants') is not None:
            r['status'] = 'more'
        else:
            r['status'] = 'more' if rc == 0 else 'error'
        msg = '  nc1 attempt %d: %s in %s' % (k, r['status'], fmt_secs(dt))
        if r.get('relations') is not None:
            msg += '; read %s relations' % fmt_count(r['relations'])
        if r.get('dups') is not None:
            msg += ', %s duplicates (%.1f%%), %s unique' % (fmt_count(r['dups']),
                                                           100.0 * r['dups'] / max(1, r['dups'] + r['unique']),
                                                           fmt_count(r['unique']))
        if r.get('bad'):
            msg += ', %d relations rejected by msieve' % r['bad']
        if final:
            msg += '; sieving was idle for all of it'
        emit(msg)
        if r['status'] == 'ok':
            emit('  nc1: found %d cycles, need %d -> matrix about %s columns, weight %s'
                 % (r['cycles'], r['need'], fmt_count(r['need']), fmt_count(r.get('weight') or 0)))
        elif r.get('wants') is not None:
            emit('  nc1: msieve wants %s more relations' % fmt_count(r['wants']))
        elif r['status'] == 'error':
            emit('  nc1: msieve exited with rc %s and no verdict (see logs/nc1.%d.out)' % (rc, k))
        return r

    def handle_filter_result(self, r, cum, final):
        fs = self.state.d['filter']
        p = self.state.d['params']
        if r is None or r.get('status') == 'stopped':
            check_stop()
            return
        fs['attempts'].append({'rels': cum, 'status': r['status'], 'wants': r.get('wants'),
                               'cycles': r.get('cycles'), 'need': r.get('need'), 'secs': r.get('secs')})
        if r['status'] == 'ok':
            if fs['success_at'] is None:
                fs['success_at'] = cum
                fs['goal'] = int(math.ceil(cum * (1 + self.args.oversieve / 100.0)))
                emit('first filtering success at %s raw relations (%.2f x target); oversieve goal %s (+%.1f%%)'
                     % (fmt_count(cum), cum / p['target'], fmt_count(fs['goal']), self.args.oversieve))
            # only a synchronous attempt saw every relation: a background one
            # always has a chunk in flight that is appended after it
            if final and cum == self.state.d['sieve']['cum_rels'] and cum >= fs['goal']:
                fs['final_ok'] = True
                fs['matrix_need'] = r.get('need')
                fs['matrix_weight'] = r.get('weight')
                emit('filtering complete on all %s relations' % fmt_count(cum))
        elif r['status'] in ('more', 'error'):
            if final:
                # a final attempt that fails: back to normal retry mode
                fs['success_at'] = None
                fs['goal'] = None
            wants = r.get('wants') or 0
            step = max(min(wants, 0.25 * p['target']), 0.04 * p['target'])
            fs['next_at'] = int(cum + step)
            emit('next msieve -nc1 attempt at %s raw relations' % fmt_count(fs['next_at']))
            if r['status'] == 'error' and len([a for a in fs['attempts'] if a['status'] == 'error']) >= 3:
                raise StageError('msieve -nc1 failed three times without a verdict (see logs/nc1.*.out)')
        self.state.save()

    # -- (f) linear algebra -------------------------------------------------------

    def linear_algebra(self):
        st = self.state.d
        la = st.setdefault('la', {'done': False})
        if la.get('done') and os.path.exists(self.path('msieve.dat.dep')):
            emit('linear algebra already done: %d dependencies' % la['deps'])
            return True
        fs = st['filter']
        weight = fs.get('matrix_weight') or 0
        ncols = fs.get('matrix_need') or 0
        tot, free = gpu_memory_mib()
        need_mib = (7.0 * weight * 1.3) / 2 ** 20 + 512
        use_gpu = (not self.args.no_gpu_la) and self.tools.have_cuda_la() and free is not None and need_mib < free
        why = ('--no-gpu-la' if self.args.no_gpu_la else 'msieve-cuda not built' if not self.tools.have_cuda_la()
               else 'no GPU' if free is None else
               'matrix needs ~%d MiB > %d MiB free VRAM' % (need_mib, free) if need_mib >= free else
               'matrix ~%d MiB fits in %d MiB free VRAM (7 B/nonzero rule)' % (need_mib, free))
        la['est_mib'] = int(need_mib)
        la['est_weight'] = weight
        emit('matrix ~%s columns, weight ~%s; LA on %s (%s)' % (fmt_count(ncols), fmt_count(weight),
                                                                'GPU (msieve-cuda)' if use_gpu else 'CPU (-t %d)' % self.threads, why))
        restart = la.get('started') and os.path.exists(self.path('msieve.dat.chk'))
        for gpu in ([True, False] if use_gpu else [False]):
            ok = self._run_la(gpu, restart)
            check_stop()
            if ok:
                break
            if gpu:
                emit('warning: GPU linear algebra failed; falling back to CPU msieve')
                restart = False
        if not ok:
            return False
        return True

    def _run_la(self, gpu, restart):
        st = self.state.d
        la = st['la']
        la['started'] = True
        la['gpu'] = gpu
        self.state.save()
        for f in (['msieve.dat.dep'] + ([] if restart else ['msieve.dat.chk'])):
            if os.path.exists(self.path(f)):
                os.remove(self.path(f))
        binary = self.tools.msieve_cuda if gpu else self.tools.msieve
        logp = self.path('msieve.log')
        off = os.path.getsize(logp) if os.path.exists(logp) else 0
        mon = LanczosMonitor(logp, off, self.telem if gpu else None)
        base_mib = gpu_mem_used_mib() if gpu else None
        peak = [base_mib or 0]

        def poll_vram():
            u = gpu_mem_used_mib()
            if u is not None and u > peak[0]:
                peak[0] = u
            return False
        cmd = [binary, '-s', 'msieve.dat', '-l', 'msieve.log', '-nf', 'msieve.fb', '-t', str(self.threads), '-v',
               '-ncr' if restart else '-nc2']
        emit('msieve %s%s' % ('-ncr (resume from msieve.dat.chk)' if restart else '-nc2',
                              ' on the GPU' if gpu else ' on the CPU'))
        t0 = time.monotonic()
        lock = self.gpu_lock('msieve-cuda LA') if gpu else GpuLock(None, '')
        with lock:
            rc = run_proc(cmd, self.workdir, os.path.join(self.logs, 'nc2.%s.out' % ('gpu' if gpu else 'cpu')),
                          line_cb=mon.line, heartbeat=mon.heartbeat, hb_every=HB_SECS[0],
                          poll=poll_vram if gpu else None, poll_every=1.0,
                          stop_sig=signal.SIGINT, stop_grace=60)
        check_stop()
        if gpu and base_mib is not None:
            peak[0] = max(peak[0], mon.peak_mib or 0)
            la['vram'] = vram_report(base_mib, peak[0], la.get('est_mib'), mon.matrix, la.get('est_weight'))
            self.state.save()
            emit('  ' + la['vram']['text'])
        text = read_from(logp, off)
        m = re.findall(r'recovered (\d+) nontrivial dependencies', text)
        dt = time.monotonic() - t0
        if rc == 0 and m and int(m[-1]) > 0 and os.path.exists(self.path('msieve.dat.dep')):
            la['done'] = True
            la['deps'] = int(m[-1])
            self.state.save()
            emit('linear algebra: %d nontrivial dependencies in %s (%s)' % (la['deps'], fmt_secs(dt), mon.summary()))
            return True
        emit('linear algebra failed (rc %s, %s)' % (rc, 'no dependencies' if not m else '%s deps' % m[-1]))
        return False

    # -- (g) square root ----------------------------------------------------------

    def _msieve_fb_signature(self):
        try:
            with open(self.path('msieve.fb'), 'rb') as f:
                return hashlib.sha1(f.read()).hexdigest()
        except OSError:
            return None

    def square_root(self):
        st = self.state.d
        sq = st.setdefault('sqrt', {'tried': []})
        self.sqrt_refused = None
        # dependencies recorded as tried were tried with a particular msieve.fb: after a polynomial/driver fix (e.g. the
        # sign of A0..Ad, see msieve_alg_coeffs) or by an older driver that did not record it, try them all again
        sig = self._msieve_fb_signature()
        if sq['tried'] and sq.get('fb_sig') != sig:
            emit('sqrt: msieve.fb is not the one the %d earlier square-root attempts used (changed, or made by an older '
                 'driver); trying all dependencies again' % len(sq['tried']))
            sq['tried'] = []
        sq['fb_sig'] = sig
        self.state.save()
        ndeps = st['la']['deps']
        todo = [k for k in range(1, min(ndeps, 64) + 1) if k not in sq['tried']]
        avail = mem_available_bytes() or 8 << 30
        batch = max(1, min(self.threads, 8, int(avail // (3 << 30))))
        emit('%d dependencies; running msieve -nc3 in parallel batches of %d (one process per dependency)'
             % (ndeps, batch))
        while todo:
            check_stop()
            deps, todo = todo[:batch], todo[batch:]
            found = self._sqrt_batch(deps)
            if self.sqrt_refused:
                # msieve did not even try: the other dependencies would be refused the same way, and
                # they must stay in the todo list of a rerun
                raise StageError('msieve square root refused the polynomial ("%s"); this is a polynomial/driver '
                                 'problem, more relations will not help (see logs/sqrt.dep*.log)' % self.sqrt_refused)
            sq['tried'] += deps
            self.state.save()
            if found:
                return found
        return None

    def _sqrt_batch(self, deps):
        procs = {}
        t0 = time.monotonic()
        for k in deps:
            logp = self.path('sqrt.dep%d.log' % k)
            if os.path.exists(logp):
                os.remove(logp)
            out = open(os.path.join(self.logs, 'nc3.dep%d.out' % k), 'ab')
            p = subprocess.Popen([self.tools.msieve, '-s', 'msieve.dat', '-l', 'sqrt.dep%d.log' % k, '-nf', 'msieve.fb',
                                  '-t', '1', '-v', '-nc3', 'dep_first=%d dep_last=%d' % (k, k)],
                                 cwd=self.workdir, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
            out.close()
            with CHILDREN_LOCK:
                CHILDREN.add(p)
            procs[k] = p
        emit('sqrt: dependencies %s started' % ','.join(map(str, deps)))
        found = None
        last_hb = time.monotonic()
        try:
            while procs and not found:
                time.sleep(0.5)
                if STOP.is_set():
                    for p in procs.values():
                        try:
                            os.killpg(p.pid, signal.SIGTERM)
                        except Exception:
                            pass
                    for p in procs.values():
                        p.wait()
                    raise Interrupted()
                for k, p in list(procs.items()):
                    if p.poll() is None:
                        continue
                    del procs[k]
                    with CHILDREN_LOCK:
                        CHILDREN.discard(p)
                    logp = self.path('sqrt.dep%d.log' % k)
                    text = open(logp).read() if os.path.exists(logp) else ''
                    if os.path.exists(logp):
                        shutil.copy(logp, os.path.join(self.logs, 'sqrt.dep%d.log' % k))
                    facs = [int(f) for _, _, f in re.findall(r'\b(prp|p|c)(\d+) factor: (\d+)', text)]
                    facs = [f for f in facs if 1 < f < self.n and self.n % f == 0]
                    if facs:
                        emit('sqrt: dependency %d split N after %s: %s' % (
                            k, fmt_secs(time.monotonic() - t0),
                            ', '.join('%d digits' % ndigits(f) for f in facs)))
                        found = facs
                        break
                    refused = re.search(r'cannot handle[^\n]*', text)
                    if refused:
                        self.sqrt_refused = refused.group(0).strip()
                        emit('sqrt: dependency %d: msieve refused the polynomial: %s' % (k, self.sqrt_refused))
                        continue
                    emit('sqrt: dependency %d gave no factor (%s)' % (
                        k, 'GCD is 1' if 'no factor found' in text else 'rc %s' % p.returncode))
                if time.monotonic() - last_hb >= HB_SECS[0] and procs:
                    last_hb = time.monotonic()
                    emit('sqrt: dependencies %s still running (%s)' % (
                        ','.join(map(str, sorted(procs))), fmt_secs(time.monotonic() - t0)))
        finally:
            left = dict(procs)
            if left:
                alive = stop_procs(left)
                for p in left.values():
                    with CHILDREN_LOCK:
                        CHILDREN.discard(p)
                if found:
                    emit('sqrt: a dependency split N; stopped the %d remaining dependency process%s (%s) -- %s'
                         % (len(left), '' if len(left) == 1 else 'es', ','.join(map(str, sorted(left))),
                            'all confirmed gone' if not alive else 'STILL ALIVE: pids %s' % alive))
        return found

    # -- driver -----------------------------------------------------------------------

    def run(self):
        """Returns a list of nontrivial divisors of n."""
        CON.attach(self.path('console.log'))
        self.state.d.setdefault('started', time.strftime('%Y-%m-%d %H:%M:%S'))
        self.state.d['sessions'] = self.state.d.get('sessions', 0) + 1
        self.state.save()
        emit('NFS on a %d-digit composite; workdir %s (session %d)' % (self.d, self.workdir, self.state.d['sessions']))
        if self.state.d.get('result'):
            emit('this number was already split in an earlier session')
            return [int(x) for x in self.state.d['result']]
        self.tools.ensure_built(self.workdir)
        # pre-flight: refuse before the (possibly hours-long) polyselect
        if not self.state.d.get('params'):
            pre = select_row(self.d)
            if self.args.target_rels:
                pre['target'] = int(self.args.target_rels)
            emit('pre-flight checks for parameter row c%d:' % pre['d'])
            check_vram(pre, fatal=True)
            self.disk_check(pre, fatal=True)
        self.stage('polyselect', '(b) polynomial selection', self.polyselect)
        self.stage('params', '(c) parameter choice', self.choose_params)
        while True:
            self.stage('sieve', '(d,e) sieving + filtering', self.sieve_and_filter)
            ok = self.stage('linalg', '(f) linear algebra', self.linear_algebra)
            if ok:
                break
            emit('linear algebra gave no usable dependencies: oversieving 5% more and filtering again')
            fs = self.state.d['filter']
            fs['final_ok'] = False
            fs['goal'] = int(self.state.d['sieve']['cum_rels'] * 1.05)
            fs['success_at'] = fs['success_at'] or self.state.d['sieve']['cum_rels']
            self.state.d['la'] = {'done': False}
            self.state.save()
        facs = self.stage('sqrt', '(g) square root', self.square_root)
        if not facs:
            raise StageError('no dependency split N; sieve more (rerun with a larger --oversieve)')
        self.state.d['result'] = [str(f) for f in facs]
        self.state.save()
        return facs

    def cleanup(self):
        if self.args.keep_raw_logs:
            return
        removed, kept = 0, 0
        for path, size in cleanup_plan(self.workdir):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                removed += size
            except Exception:
                pass
        for dp, _, fns in os.walk(self.workdir):
            kept += sum(os.path.getsize(os.path.join(dp, f)) for f in fns if os.path.exists(os.path.join(dp, f)))
        emit('cleanup: removed %sB of relations, matrix and other large files from %s; kept %sB of diagnostics '
             '(state.json, console.log, telemetry.tsv, factors.txt, nfs.poly/job, msieve/sqrt/CADO logs; '
             '--keep-raw-logs keeps everything)' % (fmt_count(removed), self.workdir, fmt_count(kept)))

    def write_factors(self, primes, total_secs):
        """WORKDIR/factors.txt: N, its prime factors (with multiplicity) and the time taken."""
        st = self.state.d
        times = st.get('stage_times', {})
        facs = prime_factors_of(self.n, primes)
        lines = ['N = %d' % self.n, 'digits = %d' % self.d,
                 'factors = %s' % ' * '.join(map(str, facs)),
                 'product_check = %s' % (prod_of(facs) == self.n),
                 'total_time_s = %.1f   (wall clock of the invocation that finished the job)' % total_secs,
                 'nfs_stage_time_s = %.1f   (sum of the stage times over %d session(s))'
                 % (sum(v for k, v in times.items() if k != 'filter'), st.get('sessions', 1))]
        lines += ['  %-10s %.1f s' % (k, v) for k, v in times.items()]
        lines.append('finished = %s' % time.strftime('%Y-%m-%d %H:%M:%S'))
        with open(self.path('factors.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        emit('wrote %s' % self.path('factors.txt'))


# Files cleanup always keeps (they are small diagnostics), whatever their size.
KEEP_FILES = ('state.json', 'console.log', 'telemetry.tsv', 'factors.txt', 'nfs.poly', 'nfs.job', 'msieve.log',
              'msieve.fb', 'worktodo.ini')
CLEANUP_BIG_BYTES = 8 << 20   # any other file above this is relations/matrix/cycle data or a huge raw log


def prod_of(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def prime_factors_of(n, primes):
    """The primes (with multiplicity) of `primes` that make up n, ascending."""
    out = []
    for p in sorted(set(primes)):
        while n % p == 0:
            out.append(p)
            n //= p
    return out


def cleanup_plan(workdir):
    """[(path, bytes)] to delete after a verified factorisation: the relation set and every msieve
    work file (msieve.dat*), the factor-base cache, the chunk directory, and any other file over
    CLEANUP_BIG_BYTES.  Small diagnostics (KEEP_FILES, sqrt.dep*.log, logs/, cado/ logs) stay."""
    plan = []
    def size_of(p):
        if os.path.isdir(p):
            return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs)
        return os.path.getsize(p)
    top = set()
    for pat in ('msieve.dat', 'msieve.dat.*', 'alg.roots1', 'chunks'):
        for f in glob.glob(os.path.join(workdir, pat)):
            top.add(f)
    for f in sorted(top):
        plan.append((f, size_of(f)))
    for dp, dns, fns in os.walk(workdir):
        dns[:] = [d for d in dns if os.path.join(dp, d) not in top]
        for fn in fns:
            p = os.path.join(dp, fn)
            if p in top or (dp == workdir and fn in KEEP_FILES) or os.path.islink(p):
                continue
            if os.path.getsize(p) > CLEANUP_BIG_BYTES:
                plan.append((p, os.path.getsize(p)))
    return plan


# ----------------------------------------------------------------------------
# Output monitors / parsers
# ----------------------------------------------------------------------------

def count_lines(path):
    n = 0
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            n += b.count(b'\n')
    return n


def read_from(path, off):
    if not os.path.exists(path):
        return ''
    with open(path, 'rb') as f:
        f.seek(off)
        return f.read().decode('utf-8', 'replace')


def parse_nc1(text):
    r = {'cycles': None, 'need': None, 'wants': None, 'weight': None, 'relations': None,
         'dups': None, 'unique': None, 'bad': 0}
    for m in re.finditer(r'found (\d+) cycles, need (\d+)', text):
        r['cycles'], r['need'] = int(m.group(1)), int(m.group(2))
    for m in re.finditer(r'weight of (\d+) cycles is about (\d+)', text):
        r['weight'] = int(m.group(2))
    for m in re.finditer(r'(?:wants|need) (\d+) more relations', text):
        r['wants'] = int(m.group(1))
    for m in re.finditer(r'found \d+ hash collisions in (\d+) relations', text):
        r['relations'] = int(m.group(1))
    for m in re.finditer(r'found (\d+) duplicates and (\d+) unique relations', text):
        r['dups'], r['unique'] = int(m.group(1)), int(m.group(2))
    r['bad'] = len(re.findall(r'error -\d+ reading relation|relation \d+ is not valid', text))
    return r


class FilterJob(threading.Thread):
    def __init__(self, run, cum):
        super().__init__(daemon=True)
        self.run_obj, self.cum, self.result = run, cum, None

    def run(self):
        try:
            self.result = self.run_obj.run_nc1(final=False)
        except Exception as e:
            emit('warning: filtering thread error %r' % e)
            self.result = {'status': 'error'}


class MsieveLogMonitor:
    """Heartbeat: the latest meaningful msieve.log line since offset."""

    def __init__(self, path, off, what):
        self.path, self.off, self.what, self.t0 = path, off, what, time.monotonic()
        self.idle_since = None      # monotonic time since which sieving has been idle waiting for this run

    def heartbeat(self):
        text = read_from(self.path, self.off)
        lines = [l[26:].strip() if len(l) > 26 and l[3] == ' ' else l.strip() for l in text.splitlines()]
        lines = [l for l in lines if l and not l.startswith(('R0', 'R1', 'A', 'skew', 'memory use'))]
        last = lines[-1] if lines else 'starting'
        idle = ''
        if self.idle_since is not None:
            idle = ' [sieving idle for %s, waiting for this]' % fmt_secs(time.monotonic() - self.idle_since)
        return 'msieve -%s running %s: %s%s' % (self.what, fmt_secs(time.monotonic() - self.t0), last[:110], idle)


def vram_report(base_mib, peak_mib, est_mib, matrix, est_weight):
    """Peak GPU memory during the GPU LA stage against the pre-flight estimate
    (7 B per nonzero x 1.3 + 512 MiB).  matrix = msieve's (rows, cols, MB, weight) strings or None."""
    used = max(0, peak_mib - base_mib)
    r = {'baseline_mib': base_mib, 'peak_mib': peak_mib, 'used_mib': used, 'est_mib': est_mib}
    txt = 'GPU memory during LA: baseline %d MiB, peak %d MiB (+%d MiB for the solve)' % (base_mib, peak_mib, used)
    if est_mib:
        r['ratio'] = used / est_mib
        txt += '; pre-flight estimate %d MiB -> measured/estimate %.2f' % (est_mib, r['ratio'])
    weight = int(matrix[3]) if matrix else est_weight
    if matrix:
        r['msieve_matrix_mb'] = float(matrix[2])
        txt += '; msieve matrix %s MB (%s x %s)' % (matrix[2], matrix[0], matrix[1])
        r['peak_over_matrix_mb'] = used / float(matrix[2]) if float(matrix[2]) > 0 else None
        txt += ', solve/matrix %.2f' % r['peak_over_matrix_mb'] if r['peak_over_matrix_mb'] else ''
    if weight:
        r['bytes_per_nonzero'] = used * 2 ** 20 / weight
        txt += '; %.2f B per nonzero (rule assumes 7 x 1.3 + 512 MiB)' % r['bytes_per_nonzero']
    r['text'] = txt
    return r


class LanczosMonitor:
    def __init__(self, logp, off, telem=None):
        self.telem, self.peak_mib = telem, 0
        self.logp, self.off = logp, off
        self.t0 = time.monotonic()
        self.last = None
        self.matrix = None

    def line(self, s):
        m = re.search(r'linear algebra (?:completed (\d+) of (\d+) dimensions \(([\d.]+)%, ETA\s*([^)]*)\)|'
                      r'at ([\d.]+)%, ETA\s*(\S+\s*\S*))', s)
        if m:
            if m.group(3):
                self.last = (m.group(3), m.group(4).strip(), m.group(1), m.group(2))
            else:
                self.last = (m.group(5), m.group(6).strip(), None, None)
        m = re.search(r'matrix is (\d+) x (\d+) \(([\d.]+) MB\) with weight (\d+)', s)
        if m:
            self.matrix = m.groups()
        if 'commencing Lanczos iteration' in s and self.matrix:
            emit('  LA: Lanczos on a %s x %s matrix (%s MB, weight %s)' % self.matrix)

    def heartbeat(self):
        extra = ''
        if self.telem is not None:
            s = self.telem.sample('la')
            if s:
                self.peak_mib = max(self.peak_mib, s['mem_used_mib'] or 0)
                extra = '; ' + fmt_telem_short(s) + ', GPU mem %s MiB' % s['mem_used_mib']
        if self.last:
            pct, eta, a, b = self.last
            return 'LA: %s%% done (%s of %s dims), msieve ETA %s, elapsed %s%s' % (
                pct, a or '?', b or '?', eta, fmt_secs(time.monotonic() - self.t0), extra)
        return MsieveLogMonitor(self.logp, self.off, 'nc2').heartbeat()

    def summary(self):
        return 'matrix %s x %s' % (self.matrix[0], self.matrix[1]) if self.matrix else 'matrix size not parsed'


class BenchMonitor:
    EARLY_SECS, EARLY_EVERY, SAMPLE_EVERY = 90.0, 3.0, 10.0   # dense sampling for the first 90 s of a pass

    def __init__(self, runlog, cur, telem=None, tagfn=None):
        self.runlog, self.cur = runlog, cur
        self.telem, self.tagfn = telem, tagfn
        self.last_sample_t = None
        self.agg = TelemetryAgg()
        self.last_sample = None
        self.pass_info = ''
        self.warnings = 0
        self.t0 = time.monotonic()
        self.last_pass_rels = None

    def line(self, s):
        m = re.search(r'=== chunk (\d+) pass (\d+) of (\d+)', s)
        if m:
            self.pass_info = 'pass %d/%s' % (int(m.group(2)) + 1, m.group(3))
        m = re.search(r'--q-shape-passes: chunk \d+ pass \d+: (\d+) relations; (\d+) in all', s)
        if m:
            self.last_pass_rels = int(m.group(2))
        if re.search(r'(?i)\b(warning|error)\b', s) and 'NOTE' not in s:
            self.warnings += 1
            if self.warnings <= 5:
                emit('  bench: %s' % s.strip()[:150])
            elif self.warnings == 6:
                emit('  bench: further warnings only in the raw log')

    def poll(self):
        """run_proc poll hook: one GPU/host telemetry sample (TSV row + aggregate); never stops the child."""
        if self.telem is not None:
            now = time.monotonic()
            every = self.EARLY_EVERY if now - self.t0 < self.EARLY_SECS else self.SAMPLE_EVERY
            if self.last_sample_t is not None and now - self.last_sample_t < every:
                return False
            self.last_sample_t = now
            s = self.telem.sample(self.tagfn() if self.tagfn else 'sieve')
            if s:
                self.agg.add(s)
                self.last_sample = s
        return False

    def heartbeat(self):
        rec = None
        try:
            with open(self.runlog) as f:
                for line in f:
                    if ' q=' in line and ' rel=' in line:
                        rec = line
        except FileNotFoundError:
            pass
        msg = 'sieving q=[%d, %d] %s, %s elapsed' % (self.cur['qa'], self.cur['qb'], self.pass_info,
                                                    fmt_secs(time.monotonic() - self.t0))
        if rec:
            kv = dict(re.findall(r'(\w[\w/]*)=(\S+)', rec))
            msg += ': at q=%s, %s rels this pass (%s rel/s)' % (kv.get('q', '?'), fmt_count(int(kv.get('rel', 0))),
                                                              kv.get('rel/s', '?'))
        if self.last_pass_rels:
            msg += ', %s in finished passes' % fmt_count(self.last_pass_rels)
        if self.last_sample:
            msg += '; ' + fmt_telem_short(self.last_sample)
        return msg

    def summary(self):
        return '' if not self.warnings else ', %d warning lines in the raw log' % self.warnings


class CadoMonitor:
    """Watches a cado-nfs.py polyselect workdir: phase/progress from cado.out, and the
    size-optimised candidates CADO's clients upload (upload/*.polyselect1.A-B), whose
    best exp_E values are the progress signal for the early stop (no Murphy E exists
    before root optimisation)."""

    def __init__(self, cdir, log, t0, budget, plan):
        # log: cado-nfs.py's console output (appended to across attempts: start at its end)
        self.cdir, self.path = cdir, log
        self.off = os.path.getsize(log) if os.path.exists(log) else 0
        self.t0, self.budget, self.plan = t0, budget, plan
        self.phase, self.pct, self.eta = 'starting', None, None
        self.worst_expE, self.sizeopt_done, self.stop_reason = None, False, None
        self.cache = {}           # path -> (size, sorted exp_E list, best TOPK only)
        self.history = []         # (elapsed, mean exp_E of the root-opt pool)
        self.wu_history = []      # (elapsed, work units uploaded)
        self.clients = max(1, plan.get('clients', 4))
        self.topk_n = EARLY_STOP_TOPK or max(1, plan.get('nrkeep', 4))

    def _scan(self):
        try:
            with open(self.path, 'rb') as f:
                f.seek(self.off)
                data = f.read()
        except FileNotFoundError:
            return
        nl = data.rfind(b'\n')
        if nl < 0:
            return
        self.off += nl + 1
        for line in re.sub(r'\x1b\[[0-9;]*m', '', data[:nl + 1].decode('utf-8', 'replace')).splitlines():
            if 'Polynomial Selection (size optimized): Starting' in line:
                self.phase = 'size-opt'
            elif 'Polynomial Selection (size optimized): Finished' in line:
                self.sizeopt_done = True
            m = re.search(r'Marking workunit \S+ as ok \(([\d.]+)% => ETA (.*)\)', line)
            if m:
                self.pct, self.eta = m.group(1), m.group(2)
            m = re.search(r'Worst polynomial in queue now has exp_E ([\d.]+)', line)
            if m:
                self.worst_expE = float(m.group(1))

    def sizeopt_files(self):
        return sorted(f for f in glob.glob(os.path.join(self.cdir, '*.upload', '*.polyselect1.*'))
                      if re.search(r'\.polyselect1\.\d+-\d+$', f))

    def ad_values(self, files):
        n = 0
        for f in files:
            a, b = map(int, re.search(r'(\d+)-(\d+)$', f).groups())
            n += max(1, (b - a) // self.plan['incr'])
        return n

    def topk(self):
        es = []
        for f in self.sizeopt_files():
            try:
                sz = os.path.getsize(f)
            except OSError:
                continue
            if f not in self.cache or self.cache[f][0] != sz:
                self.cache[f] = (sz, sorted(e for e, _ in parse_sizeopt_file(f))[:self.topk_n])
            es += self.cache[f][1]
        return sorted(es)[:self.topk_n]

    def poll(self):
        """True (with stop_reason set) when CADO's stage 1 should be stopped now."""
        self._scan()
        el = time.monotonic() - self.t0
        top = self.topk()
        if len(top) == self.topk_n:
            v = sum(top) / len(top)
            if not self.history or v != self.history[-1][1]:
                self.history.append((el, v))
        if not self.wu_history or self.wu_history[-1][1] != len(self.cache):
            self.wu_history.append((el, len(self.cache)))
        if self.sizeopt_done:
            self.stop_reason = 'CADO finished its stage-1 range'
        elif top and el >= self.budget - self.plan['ropt_secs'] - 1.0:
            self.stop_reason = 'size-opt share of the budget spent'
        elif top and el >= EARLY_STOP_MIN * self.budget:
            # a plateau needs data: at least two rounds of work units inside the window
            t_then = el * (1 - EARLY_STOP_WINDOW)
            then = [v for t, v in self.history if t <= t_then]
            nwu = len(self.cache)
            old_wu = [k for t, k in self.wu_history if t <= t_then]
            fresh = nwu - (old_wu[-1] if old_wu else 0)
            if then and fresh >= 2 * self.clients and then[-1] - self.history[-1][1] < EARLY_STOP_EPS:
                self.stop_reason = ('early stop at %.0f%% of the budget: pool-of-%d mean exp_E %.3f -> %.3f over '
                                    'the last %d%% of the elapsed time' % (100 * el / self.budget, self.topk_n,
                                                                       then[-1], self.history[-1][1],
                                                                       100 * EARLY_STOP_WINDOW))
        return self.stop_reason is not None

    def heartbeat(self):
        self._scan()
        top = self.topk()
        msg = 'polyselect running %s' % self.phase
        if self.pct:
            msg += ' %s%% of the stage-1 range' % self.pct
        if top:
            msg += ', best exp_E %.2f (pool of %d: mean %.3f)' % (top[0], len(top), sum(top) / len(top))
        if self.worst_expE:
            msg += ', root-opt queue cut-off exp_E %.2f' % self.worst_expE
        return msg + ', %s of %s budget' % (fmt_secs(time.monotonic() - self.t0), fmt_secs(self.budget))


# ----------------------------------------------------------------------------
# Parameter description, VRAM check, projections
# ----------------------------------------------------------------------------

def describe_params(p, d):
    emit('parameter row c%d for a %d-digit N (nearest anchor; %s)' % (p['d'], d, p['source']))
    emit('  rlim %s  alim %s  lpbr %d  lpba %d  mfbr %d  mfba %d' % (
        fmt_count(p['rlim']), fmt_count(p['alim']), p['lpbr'], p['lpba'], p['mfbr'], p['mfba']))
    emit('  logI %d  J %s  region %d  lambda0/1 %s  special-q side 1 (algebraic) from %s' % (
        p['logI'], p['J'] or 2 ** (p['logI'] - 1), p['region'],
        '%s/%s' % (p['lambda0'], p['lambda1']) if p['lambda0'] is not None else 'derived by bench',
        fmt_count(p['qmin'])))
    emit('  relation target %s raw (first msieve -nc1 success expected near it)' % fmt_count(p['target']))


def check_vram(p, fatal):
    est, entries = vram_estimate_gb(p)
    tot, free = gpu_memory_mib()
    usable = (tot / 1024.0 - 0.34) if tot else 7.66
    emit('  VRAM model: %.2f GB (base for area 2^%d + 38 B x %s factor-base entries) vs %.2f GB usable on %s'
         % (est, p['logI'] + int(round(math.log2(p['J'] or 2 ** (p['logI'] - 1)))), fmt_count(entries), usable,
            gpu_name() if tot else '(nvidia-smi unavailable; assuming 8 GB)'))
    if est > usable - 0.3:
        msg = ('the factor base and bucket array of row c%d need ~%.1f GB of VRAM, more than this card has; '
               'this size is beyond what the card can sieve with these bounds' % (p['d'], est))
        if fatal:
            raise StageError(msg)
        emit('  REFUSED: ' + msg)
        return False
    return True


def vram_fits(p):
    tot, _ = gpu_memory_mib()
    usable = (tot / 1024.0 - 0.34) if tot else 7.66
    return vram_estimate_gb(p)[0] <= usable - 0.3


def max_supported_digits():
    tot, _ = gpu_memory_mib()
    usable = (tot / 1024.0 - 0.34) if tot else 7.66
    ok = [d for d in range(MIN_DIGITS, TABLE_MAX_DIGITS + 1)
          if vram_estimate_gb(select_row(d))[0] <= usable - 0.3]
    return max(ok) if ok else MIN_DIGITS


def projections(p, d, args, tools):
    gpu_la = (not args.no_gpu_la) and tools.have_cuda_la()
    st = expected_stage_seconds(d, args.threads, gpu_la, args.oversieve, p['target'])
    poly, why = polyselect_budget(d, args.threads, gpu_la, args.oversieve, p['target'], args.polyselect_budget)
    plan = cado_plan(d, poly, args.threads, cado_params(d))
    rest = st['sieve'] + st['filter'] + st['linalg'] + st['sqrt']
    emit('projection (measured c100-c147 on this RTX 3070; larger sizes are extrapolated, x2-3 error):')
    sm = st['sieve_model']
    emit('  sieving             %s for %s raw relations (%.1f us per relation, incl. %.0f%% oversieve)'
         % (fmt_secs(st['sieve']), fmt_count(st['rels']), 1e6 * st['sieve'] / st['rels'], args.oversieve))
    if sm['q_end']:
        emit('    q-range %s..%s; yield per unit q falls %.2f -> %.2f (y ~ q^-%.2f, fitted on the c147 driver run)'
             % (fmt_count(sm['q0']), fmt_count(sm['q_end']), sm['y_start'], sm['y_end'],
                SIEVE_Q_CAL[p['d']]['beta']))
    emit('  filtering (-nc1)    %s (%d serial attempts at %.1f us per relation)'
         % (fmt_secs(st['filter']), NC1_SERIAL_ATTEMPTS, interp_log(NC1_US_PER_REL, d)))
    emit('  matrix              ~%s columns (0.03 x (pi(2^lpbr)+pi(2^lpba)))' % fmt_count(matrix_estimate(p)))
    emit('  linear algebra      %s on %s' % (fmt_secs(st['linalg']), 'GPU (msieve-cuda)' if st['la_on'] == 'GPU'
                                             else 'CPU (-t %d)' % args.threads))
    emit('  square root         %s (parallel dependencies)' % fmt_secs(st['sqrt']))
    emit('  polyselect budget   %s = %.1f%% of the expected total (target %.0f%%, range %.0f-%.0f%%)'
         % (fmt_secs(poly), 100.0 * poly / (rest + poly), 100 * POLY_FRACTION,
            100 * POLY_FRACTION_RANGE[0], 100 * POLY_FRACTION_RANGE[1]))
    emit('    ' + why)
    emit('    CADO effort for it at -t %d: admax %d (default %s), %d leading coefficients, root-opt of %d '
         'candidates at ropteffort %g' % (args.threads, plan['admax'],
                                          '%g' % plan['admax_default'] if plan['admax_default'] else '?',
                                          plan['nvals'], plan['nrkeep'], plan['ropteffort']))
    total = poly + rest
    emit('  total               ~%s (polyselect included)' % fmt_secs(total))
    return total


# ----------------------------------------------------------------------------
# Top level: sanity layer and recursion
# ----------------------------------------------------------------------------

def default_workdir(n):
    s = str(n)
    return os.path.join('nfs_work', '%s_%s' % (s[:12], hashlib.sha1(s.encode()).hexdigest()[:10]))


class Unsuitable(Exception):
    pass


class Factorer:
    def __init__(self, args):
        self.args = args
        self.tools = Tools(args)
        self.stage_times = {}
        self.runs = []
        self.dry_results = []

    def sanity(self, n, depth):
        """(a) sanity checks.  Returns (primes, composites): primes as a list
        with multiplicity, composites as a list of (c, multiplicity)."""
        tag = '' if depth == 0 else '  [part] '
        s = str(n)
        emit('%sN = %s' % (tag, s if len(s) <= 90 else s[:40] + '...' + s[-40:]))
        emit('%s  %d digits, %d bits' % (tag, len(s), n.bit_length()))
        primes = []
        if n == 1:
            return [], []
        t0 = time.monotonic()
        found, c = trial_divide(n, small_primes())
        if found:
            emit('%s  trial division to 10^6: %s (%s)' % (tag, ' * '.join('%d^%d' % (p, e) if e > 1 else str(p)
                                                                          for p, e in found), fmt_secs(time.monotonic() - t0)))
            for p, e in found:
                primes += [p] * e
        else:
            emit('%s  trial division to 10^6: no factor (%s)' % (tag, fmt_secs(time.monotonic() - t0)))
        if c == 1:
            emit('%s  fully factored by trial division' % tag)
            return primes, []
        if found:
            emit('%s  cofactor: %d digits' % (tag, ndigits(c)))
        r, k = perfect_power(c)
        if k > 1:
            emit('%s  perfect power: cofactor = r^%d with r of %d digits' % (tag, k, ndigits(r)))
        else:
            emit('%s  perfect power: no' % tag)
        test = 'gmpy2.is_prime, 40 rounds' if HAVE_GMPY2 else 'Miller-Rabin, 40 random bases'
        if is_probable_prime(r):
            emit('%s  strong probable-prime test (%s): %s is PRIME' % (tag, test, 'r' if k > 1 else 'cofactor'))
            return primes + [r] * k, []
        emit('%s  strong probable-prime test (%s): composite' % (tag, test))
        return primes, [(r, k)]

    def factor(self, N):
        """Returns the list of prime factors with multiplicity; raises Unsuitable."""
        primes = []
        t0 = time.monotonic()
        banner('stage (a) sanity checks: start')
        p0, comps = self.sanity(N, 0)
        primes += p0
        self.stage_times['sanity'] = time.monotonic() - t0
        for c, k in comps:
            d = ndigits(c)
            if d < MIN_DIGITS:
                emit('the composite part has %d digits: the Number Field Sieve is the wrong tool below ~%d digits '
                     '(use SIQS/ECM, e.g. msieve or yafu); not continuing' % (d, MIN_DIGITS))
                banner('stage (a) sanity checks: done after %s' % fmt_secs(self.stage_times['sanity']))
                raise Unsuitable(primes)
            top = max_supported_digits()
            if d > TABLE_MAX_DIGITS or not vram_fits(select_row(d)):
                emit('the composite part has %d digits: above the largest size this card can sieve '
                     '(~%d digits with the parameter table; the factor base for larger bounds does not fit '
                     'the VRAM)' % (d, min(top, TABLE_MAX_DIGITS)))
                banner('stage (a) sanity checks: done after %s' % fmt_secs(self.stage_times['sanity']))
                raise Unsuitable(primes)
        banner('stage (a) sanity checks: done after %s' % fmt_secs(self.stage_times['sanity']))
        for c, k in comps:
            for q in self.factor_composite(c, 0):
                primes += [q] * k
        return primes

    def factor_composite(self, c, depth):
        """Fully factor a composite c (already through the sanity layer)."""
        d = ndigits(c)
        if self.args.dry_run:
            self.dry_run(c)
            return [c]
        if d < MIN_DIGITS:
            if depth == 0:
                raise Unsuitable([])
            return self.small_composite(c)
        workdir = self.args.workdir if depth == 0 and self.args.workdir else (
            default_workdir(c) if depth == 0 else os.path.join(self.top_workdir, 'split_%s' % default_workdir(c).split('/')[-1]))
        if depth == 0:
            self.top_workdir = os.path.abspath(workdir)
        run = NFSRun(c, workdir, self.args, self.tools)
        self.runs.append(run)
        divisors = run.run()
        g = 0
        for f in divisors:
            if 1 < f < c and c % f == 0:
                g = f
                break
        if not g:
            raise StageError('NFS returned no proper divisor')
        out = []
        for part in (g, c // g):
            emit('split part of %d digits: running the sanity checks on it' % ndigits(part))
            pp, comps = self.sanity(part, depth + 1)
            out += pp
            for cc, k in comps:
                emit('part is composite (%d digits): factoring it recursively' % ndigits(cc))
                for q in self.factor_composite(cc, depth + 1):
                    out += [q] * k
        return out

    def small_composite(self, c):
        """Composite parts below the NFS range (from a split) go to msieve's SIQS."""
        emit('composite part of %d digits is below the NFS range: factoring it with msieve SIQS' % ndigits(c))
        wd = os.path.join(self.top_workdir, 'siqs_%s' % hashlib.sha1(str(c).encode()).hexdigest()[:10])
        os.makedirs(wd, exist_ok=True)
        rc = run_proc([self.tools.msieve, '-v', '-t', str(self.args.threads), '-l', 'siqs.log', '-s', 'siqs.dat',
                       str(c)], wd, os.path.join(wd, 'siqs.out'),
                      heartbeat=lambda: 'msieve SIQS still running', hb_every=HB_SECS[0])
        check_stop()
        text = read_from(os.path.join(wd, 'siqs.log'), 0)
        facs = [int(f) for _, _, f in re.findall(r'\b(prp|p|c)(\d+) factor: (\d+)', text)]
        facs = [f for f in facs if 1 < f < c and c % f == 0]
        if not facs:
            raise StageError('msieve SIQS failed on a %d-digit part (rc %s)' % (ndigits(c), rc))
        g = facs[0]
        out = []
        for part in (g, c // g):
            pp, comps = self.sanity(part, 1)
            out += pp
            for cc, k in comps:
                for q in self.small_composite(cc) if ndigits(cc) < MIN_DIGITS else self.factor_composite(cc, 1):
                    out += [q] * k
        return out

    def dry_run(self, c):
        d = ndigits(c)
        banner('dry run: parameters and projections for the %d-digit composite' % d)
        p = select_row(d)
        if self.args.target_rels:
            p['target'] = int(self.args.target_rels)
        describe_params(p, d)
        fits = check_vram(p, fatal=False)
        projections(p, d, self.args, self.tools)
        goal = p['target'] * (1 + self.args.oversieve / 100.0)
        need = goal * BYTES_PER_REL * MSIEVE_DISK_FACTOR
        wd = self.args.workdir or default_workdir(c)
        probe = wd
        while not os.path.exists(probe):
            probe = os.path.dirname(probe) or '.'
        free = shutil.disk_usage(probe).free
        emit('  disk: need ~%sB (relations %sB + msieve files), free %sB under %s: %s'
             % (fmt_count(need), fmt_count(goal * BYTES_PER_REL), fmt_count(free), probe,
                'ok' if need < free else 'NOT ENOUGH (a real run refuses to start)'))
        mem = mem_total_bytes()
        if mem:
            nc1 = goal * NC1_BYTES_PER_REL
            emit('  RAM for msieve -nc1: ~%sB of %sB: %s' % (fmt_count(nc1), fmt_count(mem),
                 'ok' if nc1 < 0.9 * mem else 'TOO MUCH without filter_mem_mb'))
        emit('  workdir would be %s' % wd)
        self.dry_results.append({'digits': d, 'row': p['d'], 'fits_vram': fits})


def build_parser():
    ap = argparse.ArgumentParser(
        prog='gpunfs.py',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Factor ONE integer N with the Number Field Sieve on this repo\'s GPU siever:\n'
                    'sanity checks -> CADO polyselect -> parameters -> GPU sieving in special-q chunks\n'
                    '-> msieve filtering -> linear algebra (GPU msieve-cuda if the matrix fits) -> parallel sqrt.',
        epilog='''
Output: every stdout line starts with [TTTTTTTs], the elapsed time since start in
exactly 7 characters: 6 digits and one decimal point ([1.23456s], [123.456s],
[123456.s]); truncated, never rounded.  From 1,000,000 s (11.6 days) on, the
stamp is the whole number of seconds without a decimal point ([1234567s]); past
9,999,999 s it simply grows wider.  Raw tool output goes to WORKDIR/logs; the
stamped transcript is mirrored to WORKDIR/console.log.

Resuming: rerun the same command (same N, same --workdir if given).  The
polynomial, the .job, every finished chunk in msieve.dat and the chunk in
flight (bench resumes its own .part checkpoint) are reused.  Ctrl-C stops the
children cleanly; a second Ctrl-C kills them.

Sizes: about 90-230 digits; below 90 the program says NFS is the wrong tool,
above what the card's VRAM fits (8 GB: ~c225) it refuses.

Exit status: 0 = complete factorisation verified (product == N, every factor
a probable prime); 1 = error; 2 = unsuitable size (factors found so far are
printed); 3 = --dry-run finished; 130 = interrupted (resumable).''')
    ap.add_argument('N', help='the integer to factor (decimal)')
    ap.add_argument('--workdir', help='all state lives here [nfs_work/<first 12 digits>_<sha1>]')
    ap.add_argument('-t', '--threads', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                    help='CPU threads for CADO polyselect and msieve [%(default)s]')
    ap.add_argument('--gpu-lock', metavar='FILE',
                    help='hold an exclusive flock on FILE while a GPU command runs (as flock -o) [none]')
    ap.add_argument('--no-gpu-la', action='store_true', help='always run linear algebra on the CPU')
    ap.add_argument('--oversieve', type=float, default=5.0, metavar='PCT',
                    help='after the first successful filtering, sieve PCT%% more relations and filter again '
                         '(smaller matrix) [%(default)s]')
    ap.add_argument('--polyselect-budget', type=float, metavar='SECONDS',
                    help='wall-time budget for polynomial selection [12%% of the projected total run time, '
                         'at least 15 s: about 34 s at c110, 8 min at c135, 18 h at c183; --dry-run shows it]')
    ap.add_argument('--poly-from', metavar='FILE',
                    help='use the polynomial (n, skew, cN, Y0, Y1) from this .job/.poly instead of running '
                         'polyselect; its bounds are ignored (the parameter table decides)')
    ap.add_argument('--no-ropt-pin', action='store_true',
                    help='do not pin polyselect_ropt to the P-cores of a hybrid Intel CPU [pinned when '
                         '%s exists and has at least -t CPUs]' % PCORE_SYSFS)
    ap.add_argument('--target-rels', type=int, metavar='N', help='override the raw relation target')
    ap.add_argument('--chunk-secs', type=float, metavar='S',
                    help='aim for sieve chunks of about S seconds [size-scaled, 60-1200]')
    ap.add_argument('--heartbeat', type=float, default=60.0, metavar='S',
                    help='progress line at least every S seconds during long steps [%(default)s]')
    ap.add_argument('--dry-run', action='store_true',
                    help='sanity checks, chosen parameters, projected relation target/time; no heavy work')
    ap.add_argument('--keep-raw-logs', action='store_true',
                    help='after a verified factorisation keep everything, relations and msieve matrix files '
                         'included (default: delete only the large relation/matrix/cycle files and keep the '
                         'diagnostics: state.json, console.log, telemetry.tsv, factors.txt, nfs.poly, nfs.job, '
                         'msieve/sqrt/polyselect logs, raw tool logs)')
    return ap


def stamped_help(parser):
    for line in parser.format_help().rstrip('\n').split('\n'):
        emit(line)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    if any(a in ('-h', '--help') for a in argv):
        stamped_help(parser)
        return EXIT_OK
    args = parser.parse_args(argv)
    HB_SECS[0] = max(1.0, args.heartbeat)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    t_start = time.monotonic()
    text = args.N.strip()
    banner('gpunfs.py: GNFS driver (%s)' % ('gmpy2 %s' % gmpy2.version() if HAVE_GMPY2 else 'pure-Python arithmetic'))
    if not re.fullmatch(r'\+?[0-9]+', text):
        emit('invalid input %r: N must be a positive decimal integer' % args.N[:60])
        return EXIT_ERROR
    N = int(text)
    if N < 2:
        emit('N = %d: nothing to factor (need N >= 2)' % N)
        return EXIT_ERROR
    emit('host: %d CPU threads (using -t %d), %s, GPU lock %s' % (
        os.cpu_count() or 0, args.threads, gpu_name(), args.gpu_lock or 'none'))
    f = Factorer(args)
    code = EXIT_ERROR
    primes = None
    try:
        primes = f.factor(N)
    except Unsuitable as u:
        found = u.args[0] if u.args else []
        if found:
            emit('prime factors found before stopping: %s' % ' * '.join(map(str, sorted(found))))
        return EXIT_UNSUITABLE
    except Interrupted:
        emit('interrupted: state saved; rerun the same command to resume')
        return EXIT_INTERRUPTED
    except StageError as e:
        emit('ERROR: %s' % e)
        return EXIT_ERROR
    finally:
        total = time.monotonic() - t_start
    if args.dry_run and f.dry_results:
        emit('dry run complete in %s; nothing was factored by NFS' % fmt_secs(total))
        return EXIT_DRYRUN
    # (h) final report
    banner('stage (h) final report')
    primes = sorted(primes)
    prod = 1
    for p in primes:
        prod *= p
    all_prime = all(is_probable_prime(p) for p in primes)
    ok = prod == N and all_prime
    emit('N = %s' % N)
    emit('%d prime factor%s:' % (len(primes), '' if len(primes) == 1 else 's'))
    for p in primes:
        emit('  p%d = %d' % (ndigits(p), p))
    emit('product of the factors == N: %s; every factor a probable prime: %s' % (prod == N, all_prime))
    times = dict(f.stage_times)
    for run in f.runs:
        for k, v in run.state.d.get('stage_times', {}).items():
            times[k] = times.get(k, 0.0) + v
    order = ['sanity', 'polyselect', 'params', 'sieve', 'filter', 'linalg', 'sqrt']
    emit('stage times (accumulated over all sessions; filtering overlaps sieving and is also inside it):')
    for k in order + sorted(set(times) - set(order)):
        if k in times:
            emit('  %-12s %12.1f s' % (k, times[k]))
    emit('  %-12s %12.1f s  (wall clock of this invocation)' % ('total', total))
    for run in f.runs:
        pb = run.state.d.get('poly_budget')
        if pb and total > 0 and getattr(run, 'poly_ran', False):   # not when a saved polynomial was reused
            emit('polyselect: %s = %.1f%% of the total (budget %s, %s; %s)'
                 % (fmt_secs(pb['spent']), 100.0 * pb['spent'] / total, fmt_secs(pb['budget']),
                    pb.get('basis', ''), pb['stop']))
    if ok:
        emit('FACTORED: %s' % ' * '.join(map(str, primes)))
        for run in f.runs:
            try:
                run.write_factors(primes, total)
            except Exception as e:
                emit('warning: could not write factors.txt: %r' % e)
            run.cleanup()
        return EXIT_OK
    emit('ERROR: factorisation could not be verified')
    return EXIT_ERROR


if __name__ == '__main__':
    try:
        rc = main()
    finally:
        CON.detach_all()
    sys.exit(rc)
