#!/usr/bin/env python3
"""Unit-ish tests for gpunfs.py: the time stamp, the arithmetic and the sanity
layer (no GPU work).  Run from anywhere:  python3 bench/nfsdriver_tests/test_gpunfs.py
Numbers come from numbers.tsv (our own random primes, gen_numbers.py)."""
import os
import re
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
import gpunfs  # noqa: E402

STAMP = re.compile(r'^\[(?=[0-9.]{7}s\])[0-9]*\.?[0-9]*s\]( |$)')


def numbers():
    out = {}
    with open(os.path.join(HERE, 'numbers.tsv')) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            name, d, n, fs = line.rstrip('\n').split('\t')
            out[name] = (int(n), [int(x) for x in fs.split('*')])
    return out


def run(*args):
    p = subprocess.run([sys.executable, os.path.join(REPO, 'gpunfs.py')] + list(args),
                       capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout


class Stamp(unittest.TestCase):
    def check(self, secs_ns, want):
        self.assertEqual(gpunfs.stamp_text(secs_ns), want)

    def test_widths(self):
        S = 1_000_000_000
        self.check(0, '0.00000')
        self.check(int(1.23456789 * S), '1.23456')
        self.check(9 * S + 999_999_600, '9.99999')        # truncated, not rounded to 10.00000
        self.check(99 * S + 999_999_999, '99.9999')
        self.check(123 * S + 456_789_000, '123.456')
        self.check(12345 * S + 678_000_000, '12345.6')
        self.check(999_999 * S + 990_000_000, '999999.')
        self.check(123_456 * S, '123456.')
        self.check(1_000_000 * S, '1000000')
        self.check(9_999_999 * S + 5, '9999999')
        for t in (0, 1, 999_999_999, 10 * S, 99_999 * S + S - 1, 100_000 * S, 999_999 * S + S - 1):
            s = gpunfs.stamp_text(t)
            self.assertEqual(len(s), 7, s)
            self.assertLessEqual(s.count('.'), 1)


class Arithmetic(unittest.TestCase):
    def test_trial_divide(self):
        f, c = gpunfs.trial_divide(2 ** 5 * 3 * 999983 * 1000003, gpunfs.small_primes())
        self.assertEqual(f, [(2, 5), (3, 1), (999983, 1)])
        self.assertEqual(c, 1000003)      # left for the prime test
        f, c = gpunfs.trial_divide(2 * 3 * 1000003, gpunfs.small_primes())
        self.assertEqual((f, c), ([(2, 1), (3, 1), (1000003, 1)], 1))  # p^2 > cofactor: prime

    def test_perfect_power(self):
        p = 1000000000039
        self.assertEqual(gpunfs.perfect_power(p ** 6), (p, 6))
        self.assertEqual(gpunfs.perfect_power(p * (p + 2)), (p * (p + 2), 1))

    def test_prp_both_paths(self):
        p, q = 4393731606090490270976856857072935367013962329971543787, 9561533588064024919177222931934189394223402494718307323
        for use_gmpy in (True, False):
            saved = gpunfs.HAVE_GMPY2
            gpunfs.HAVE_GMPY2 = use_gmpy and saved
            try:
                self.assertTrue(gpunfs.is_probable_prime(p))
                self.assertFalse(gpunfs.is_probable_prime(p * q))
                self.assertFalse(gpunfs.is_probable_prime(561))  # Carmichael
                self.assertEqual(gpunfs.iroot(p ** 3, 3), (p, True))
            finally:
                gpunfs.HAVE_GMPY2 = saved

    def test_table(self):
        gpunfs.validate_rows()
        self.assertEqual(gpunfs.select_row(110)['d'], 110)
        self.assertEqual(gpunfs.select_row(186)['d'], 183)
        self.assertEqual(gpunfs.select_row(226)['d'], 230)


class Sanity(unittest.TestCase):
    """End to end through the CLI: trivially factored cases exit 0 with a verified
    product; too-small composites exit 2; dry runs exit 3."""

    def assert_stamped(self, out):
        for line in out.splitlines():
            self.assertRegex(line, STAMP)

    def test_trivial_cases(self):
        nums = numbers()
        for name in ('prime30', 'primesq', 'primepow7', 'smallfactors'):
            n, fs = nums[name]
            rc, out = run(str(n))
            self.assert_stamped(out)
            self.assertEqual(rc, 0, name)
            self.assertIn('FACTORED: ' + ' * '.join(map(str, sorted(fs))), out, name)
            self.assertIn('product of the factors == N: True', out)

    def test_too_small(self):
        n, _ = numbers()['c80_p40p40']
        rc, out = run(str(n))
        self.assert_stamped(out)
        self.assertEqual(rc, 2)
        self.assertIn('wrong tool', out)

    def test_c100_dry_run(self):
        n, _ = numbers()['c100']
        rc, out = run(str(n), '--dry-run')
        self.assert_stamped(out)
        self.assertEqual(rc, 3)
        self.assertIn('parameter row c100', out)

    def test_small_factor_times_c100(self):
        n, _ = numbers()['c100']
        rc, out = run(str(n * 7 * 7 * 999983), '--dry-run')
        self.assertEqual(rc, 3)
        self.assertIn('trial division to 10^6: 7^2 * 999983', out)
        self.assertIn('parameter row c100', out)

    def test_bad_input(self):
        rc, out = run('12x3')
        self.assert_stamped(out)
        self.assertEqual(rc, 1)

    def test_too_big(self):
        p = gpunfs.gmpy2.next_prime(3 * 10 ** 119) if gpunfs.HAVE_GMPY2 else None
        if p is None:
            self.skipTest('needs gmpy2 to build the test number quickly')
        q = gpunfs.gmpy2.next_prime(7 * 10 ** 120)
        rc, out = run(str(int(p) * int(q)))  # 241 digits, no small factors
        self.assert_stamped(out)
        self.assertEqual(rc, 2)
        self.assertIn('above the largest size', out)

    def test_help_stamped(self):
        rc, out = run('--help')
        self.assertEqual(rc, 0)
        self.assert_stamped(out)
        self.assertIn('1,000,000 s', out)


class Monitors(unittest.TestCase):
    def test_lanczos_progress(self):
        # lines as msieve-cuda -nc2 -v prints them (lafilter c135 run)
        m = gpunfs.LanczosMonitor('/nonexistent', 0)
        m.line('matrix is 1869359 x 1869587 (561.4 MB) with weight 133045622 (71.16/col)')
        m.line('commencing Lanczos iteration')
        m.line('linear algebra completed 20245 of 1869587 dimensions (1.1%, ETA 0h13m)    ')
        hb = m.heartbeat()
        self.assertIn('1.1% done (20245 of 1869587 dims), msieve ETA 0h13m', hb)
        m.line('linear algebra at 1.6%, ETA 0h13m')
        self.assertIn('1.6% done', m.heartbeat())
        self.assertEqual(m.summary(), 'matrix 1869359 x 1869587')

    def test_nc1_parse(self):
        r = gpunfs.parse_nc1('found 1974414 hash collisions in 9529994 relations\n'
                             'found 2116838 duplicates and 7413156 unique relations\n'
                             'filtering wants 1000000 more relations\n')
        self.assertEqual((r['relations'], r['dups'], r['wants'], r['cycles']), (9529994, 2116838, 1000000, None))
        r = gpunfs.parse_nc1('found 263398 cycles, need 253815\nweight of 253815 cycles is about 23333302 (91.93/cycle)\n')
        self.assertEqual((r['cycles'], r['need'], r['weight']), (263398, 253815, 23333302))


class PolyBudget(unittest.TestCase):
    """Polynomial selection gets 12% of the projected total; the projection is
    checked against the measured c100/c110 driver runs and the lafilter c135 job."""

    def rest(self, d):
        st = gpunfs.expected_stage_seconds(d, 8, True)
        return st['sieve'] + st['filter'] + st['linalg'] + st['sqrt']

    def test_fraction(self):
        for d in range(105, 231, 5):
            b, why = gpunfs.polyselect_budget(d, 8, True)
            total = gpunfs.expected_total_seconds(d, 8, True)
            self.assertAlmostEqual(b / total, gpunfs.POLY_FRACTION, places=9)
            self.assertAlmostEqual(b / (self.rest(d) + b), gpunfs.POLY_FRACTION, places=9)
            self.assertIn('expected total', why)
        lo, hi = gpunfs.POLY_FRACTION_RANGE
        self.assertTrue(lo <= gpunfs.POLY_FRACTION <= hi)

    def test_monotone_and_scale(self):
        prev = 0
        # (not every digit: the table's relation targets step down at c145->c147 and c173->c175)
        for d in (90, 100, 110, 120, 135, 143, 150, 165, 183, 194, 220, 230):
            t = gpunfs.expected_total_seconds(d, 8, True)
            self.assertGreater(t, prev)
            prev = t
        b = {d: gpunfs.polyselect_budget(d, 8, True)[0] for d in (110, 135, 183)}
        self.assertTrue(20 < b[110] < 60, b)            # tens of seconds
        self.assertTrue(5 * 60 < b[135] < 30 * 60, b)   # minutes
        self.assertTrue(6 * 3600 < b[183], b)           # many hours

    def test_calibration(self):
        # stage times after polyselect: c100 run 120 s, c110 run 228 s (bench/nfsdriver_tests),
        # c135 lafilter 1733 s sieve + 2 x 362 s nc1 + 859 s GPU LA + 295 s sqrt
        for d, measured in ((100, 120.0), (110, 228.0), (135, 1733 + 2 * 362 + 859 + 295)):
            self.assertLess(abs(self.rest(d) / measured - 1), 0.25, (d, self.rest(d), measured))

    def test_floor_override_cpu_la(self):
        b, why = gpunfs.polyselect_budget(90, 8, True)
        self.assertEqual(b, gpunfs.POLY_FLOOR_SECS)
        self.assertIn('floor', why)
        b, why = gpunfs.polyselect_budget(135, 8, True, override=77)
        self.assertEqual(b, 77)
        self.assertIn('--polyselect-budget', why)
        self.assertGreater(gpunfs.expected_total_seconds(135, 8, False), gpunfs.expected_total_seconds(135, 8, True))
        self.assertGreater(gpunfs.expected_total_seconds(135, 4, False), gpunfs.expected_total_seconds(135, 16, False))

    def test_cado_plan_fits(self):
        for d in (100, 110, 120, 135, 150, 183, 220):
            cp = gpunfs.cado_params(d)
            if not cp:
                self.skipTest('CADO params files not present')
            b = gpunfs.polyselect_budget(d, 8, True)[0]
            pl = gpunfs.cado_plan(d, b, 8, cp)
            self.assertGreater(pl['admax'], pl['admin'])
            self.assertEqual((pl['admax'] - pl['admin']) % pl['adrange'], 0)
            self.assertLessEqual(pl['adrange'], pl['adrange_default'])
            self.assertGreaterEqual(pl['nrkeep'], gpunfs.ROPT_MIN_CANDIDATES)
            self.assertLessEqual(pl['nrkeep'], max(pl['nrkeep_default'], gpunfs.ROPT_MIN_CANDIDATES))
            self.assertLessEqual(pl['ropt_secs'], gpunfs.ROPT_SHARE * b + 1e-6 + pl['ropt_secs'] * (pl['nrkeep'] == gpunfs.ROPT_MIN_CANDIDATES))


SIZEOPT = """# Raw polynomial:
# n: 1001
# c0: 5
# raw exp_E 30.00, lognorm 36.99, skew 1.0, 3 rroots
#
# Size-optimized polynomial:
n: 1001
Y0: -7
Y1: 3
c0: 11
c1: 12
c5: 60
# exp_E %s, lognorm 34.63, skew 140.41, 5 rroots

"""

ROPT = """### root-optimized polynomial 0 ###
n: 1001
Y0: -7
Y1: 3
c0: 11
c1: 13
c5: 60
skew: 120.5
# side 1 lognorm 33.00, E 28.40, alpha -4.61 (proj -2.10), 5 real roots
# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=%s
### Best MurphyE so far is 4.759e-06, av. exp_E 27.88, av. E 28.15
"""



FAKE_ROPT = """#!/bin/sh
# fake polyselect_ropt: sleep $FAKE_SLEEP s per batch, then one root-optimised block per input candidate
sleep ${FAKE_SLEEP:-0}
n=$(grep -c '^n:' "$4")
i=0
while [ $i -lt $n ]; do
  printf '### root-optimized polynomial %d ###\\nn: 1001\\nY0: -7\\nY1: 3\\nc0: 11\\nc1: 13\\nc5: 60\\nskew: 120.5\\n# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=%s\\n' $i "${FAKE_E:-4.0e-06}"
  i=$((i+1))
done
"""


class RootOptBudget(unittest.TestCase):
    """Hard wall-clock enforcement of the root-optimisation phase (gpunfs._root_opt)."""

    def test_batch_rules(self):
        self.assertEqual([gpunfs.ropt_batch_size(k, 100, 8) for k in (0, 8, 24)], [8, 16, 16])
        self.assertEqual(gpunfs.ropt_batch_size(0, 5, 8), 5)
        self.assertEqual(gpunfs.ropt_batch_size(16, 20, 8), 4)
        self.assertTrue(gpunfs.ropt_skip(100.0, 99.0, None, 8, 5.0))        # budget spent
        self.assertFalse(gpunfs.ropt_skip(50.0, 99.0, None, 8, 5.0))        # no rate yet: run it
        self.assertTrue(gpunfs.ropt_skip(50.0, 99.0, 4.0, 16, 5.0))         # 50 + 64 > 104
        self.assertFalse(gpunfs.ropt_skip(50.0, 99.0, 3.0, 16, 5.0))        # 50 + 48 <= 104

    def test_ropt_table_matches_measurements(self):
        # thread-seconds per candidate measured 2026-12-07 (bench/polysel): c110 5.6, c120 18.4, c135 27.7
        for d, v in ((110, 5.6), (120, 18.4), (135, 27.7)):
            self.assertLess(abs(gpunfs.interp_log(gpunfs.ROPT_TS_PER_POLY, d) / v - 1), 0.1)

    def _run(self, sleep, budget, ncand, threads=2):
        import tempfile, time as _t
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, 'ropt.sh')
            with open(fake, 'w') as f:
                f.write(FAKE_ROPT)
            os.chmod(fake, 0o755)
            os.environ['FAKE_SLEEP'] = str(sleep)
            args = gpunfs.build_parser().parse_args(['1001', '-t', str(threads), '--workdir', td])
            tools = gpunfs.Tools(args)
            tools.ropt = fake
            run = gpunfs.NFSRun(1001, td, args, tools)
            os.makedirs(run.path('cado'), exist_ok=True)
            cands = [(30.0 + i * 0.1, {'n': '1001', 'Y0': '-7', 'Y1': '3', 'c0': '11', 'c1': '13', 'c5': '60', 'skew': '120.5'})
                     for i in range(ncand)]
            plan = {'ropteffort': 1.0}
            t0 = _t.monotonic()
            poly, murphy, note = run._root_opt(cands, plan, {'I': 12, 'qmin': 1e6, 'lpb0': 26, 'lpb1': 27}, t0 + budget, budget)
            return poly, murphy, note, _t.monotonic() - t0

    def test_all_candidates_when_time_allows(self):
        poly, murphy, note, wall = self._run(0.2, 30.0, 10)
        self.assertEqual(murphy, 4.0e-06)
        self.assertIn('all 10 candidates', note)

    def test_tail_skipped_and_first_batch_always_runs(self):
        # 1 s per batch, budget 0.5 s: the first batch (2 candidates) must still run, the tail is skipped
        poly, murphy, note, wall = self._run(1.0, 0.5, 10)
        self.assertIsNotNone(poly)
        self.assertIn('tail skipped', note)
        self.assertLess(wall, 3.0)

    def _hard_kill(self, script, budget):
        import tempfile, time as _t
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, 'ropt.sh')
            with open(fake, 'w') as f:
                f.write(script.replace('@TD@', td))
            os.chmod(fake, 0o755)
            args = gpunfs.build_parser().parse_args(['1001', '-t', '2', '--workdir', td])
            tools = gpunfs.Tools(args)
            tools.ropt = fake
            run = gpunfs.NFSRun(1001, td, args, tools)
            os.makedirs(run.path('cado'), exist_ok=True)
            cands = [(30.0 + i * 0.1, {'n': '1001', 'Y0': '-7', 'Y1': '3', 'c0': '11', 'c1': '13', 'c5': '60', 'skew': '120.5'})
                     for i in range(10)]
            t0 = _t.monotonic()
            poly, murphy, note = run._root_opt(cands, {'ropteffort': 1.0}, {'I': 12, 'qmin': 1e6, 'lpb0': 26, 'lpb1': 27},
                                               t0 + budget, budget)
            return murphy, note, _t.monotonic() - t0

    def test_hard_kill_keeps_blocks_of_the_killed_batch(self):
        # the 2nd batch prints one block, then stalls: killed at budget + max(5 s, 10%), its block is kept
        script = """#!/bin/sh
n=$(grep -c '^n:' "$4")
if [ -e @TD@/seen ]; then
  printf '### root-optimized polynomial 0 ###\\nn: 1001\\nY0: -7\\nY1: 3\\nc0: 11\\nc1: 13\\nc5: 60\\nskew: 120.5\\n# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=5.0e-06\\n'
  sleep 60
else
  touch @TD@/seen
  i=0
  while [ $i -lt $n ]; do
    printf '### root-optimized polynomial %d ###\\nn: 1001\\nY0: -7\\nY1: 3\\nc0: 11\\nc1: 13\\nc5: 60\\nskew: 120.5\\n# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=4.0e-06\\n' $i
    i=$((i+1))
  done
fi
"""
        murphy, note, wall = self._hard_kill(script, 3.0)
        self.assertEqual(murphy, 5.0e-06)                  # the killed batch's block beat the first batch's
        self.assertIn('killed', note)
        self.assertLess(wall, 3.0 + 5.0 + 4.0)

    def test_hard_kill_first_batch_only_after_a_block_exists(self):
        # the very first batch prints a block and stalls: it is killed after the grace, the block is the answer;
        # a batch that has printed nothing would not be killed (it is the only way to get a polynomial)
        script = """#!/bin/sh
printf '### root-optimized polynomial 0 ###\\nn: 1001\\nY0: -7\\nY1: 3\\nc0: 11\\nc1: 13\\nc5: 60\\nskew: 120.5\\n# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=4.0e-06\\n'
sleep 60
"""
        murphy, note, wall = self._hard_kill(script, 1.0)
        self.assertEqual(murphy, 4.0e-06)
        self.assertIn('killed', note)
        self.assertLess(wall, 1.0 + 5.0 + 4.0)

        late_silent = """#!/bin/sh
sleep 8
printf '### root-optimized polynomial 0 ###\\nn: 1001\\nY0: -7\\nY1: 3\\nc0: 11\\nc1: 13\\nc5: 60\\nskew: 120.5\\n# side 1 MurphyE(Bf=1.342e+08,Bg=6.711e+07,area=2.013e+12)=4.0e-06\\n'
"""
        murphy, note, wall = self._hard_kill(late_silent, 1.0)       # silent past the grace: left alone, finishes
        self.assertEqual(murphy, 4.0e-06)
        self.assertGreater(wall, 7.5)


class RootOptPin(unittest.TestCase):
    """polyselect_ropt pinned to the P-cores of a hybrid CPU (gpunfs.ropt_pin_cpus)."""

    def test_cpulists(self):
        self.assertEqual(gpunfs.parse_cpulist('0-3,8,10-11\n'), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(gpunfs.format_cpulist([11, 0, 1, 2, 3, 8, 10]), '0-3,8,10-11')
        self.assertEqual(gpunfs.format_cpulist(gpunfs.parse_cpulist('0-11')), '0-11')

    def test_rules(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            fs = os.path.join(td, 'cpus')
            with open(fs, 'w') as f:
                f.write('0-11\n')
            allcpus = set(range(16))
            self.assertEqual(gpunfs.ropt_pin_cpus(8, fs, allcpus)[0], '0-11')            # 12600KF, -t 8
            self.assertEqual(gpunfs.ropt_pin_cpus(12, fs, allcpus)[0], '0-11')
            self.assertIsNone(gpunfs.ropt_pin_cpus(13, fs, allcpus)[0])                  # would oversubscribe
            self.assertIsNone(gpunfs.ropt_pin_cpus(4, fs, set(range(6)))[0])             # already P-cores only
            self.assertEqual(gpunfs.ropt_pin_cpus(2, fs, {4, 5, 12, 13})[0], '4-5')      # honours our own mask
            self.assertIsNone(gpunfs.ropt_pin_cpus(8, os.path.join(td, 'absent'), allcpus)[0])   # not hybrid

    def _cmdline(self, extra):
        import tempfile, time as _t
        with tempfile.TemporaryDirectory() as td:
            mine = sorted(os.sched_getaffinity(0))
            if len(mine) < 2:
                self.skipTest('needs 2 CPUs')
            fs = os.path.join(td, 'cpus')
            with open(fs, 'w') as f:
                f.write('%d,%d\n' % (mine[0], mine[1]))
            fake = os.path.join(td, 'ropt.sh')
            with open(fake, 'w') as f:
                f.write(FAKE_ROPT)
            os.chmod(fake, 0o755)
            os.environ['FAKE_SLEEP'] = '0'
            args = gpunfs.build_parser().parse_args(['1001', '-t', '2', '--workdir', td] + extra)
            tools = gpunfs.Tools(args)
            tools.ropt = fake
            run = gpunfs.NFSRun(1001, td, args, tools)
            os.makedirs(run.path('cado'), exist_ok=True)
            cands = [(30.0, {'n': '1001', 'Y0': '-7', 'Y1': '3', 'c0': '11', 'c1': '13', 'c5': '60', 'skew': '120.5'})]
            saved = gpunfs.PCORE_SYSFS
            gpunfs.PCORE_SYSFS = fs
            try:
                poly, murphy, note = run._root_opt(cands, {'ropteffort': 1.0}, {'I': 12, 'qmin': 1e6, 'lpb0': 26,
                                                   'lpb1': 27}, _t.monotonic() + 30, 30.0)
            finally:
                gpunfs.PCORE_SYSFS = saved
            self.assertIsNotNone(poly)
            with open(os.path.join(run.logs, 'polyselect.ropt.0.log')) as f:
                return [l for l in f if l.startswith('### ') and fake in l][0], (mine[0], mine[1])

    def test_root_opt_runs_under_taskset(self):
        line, (a, b) = self._cmdline([])
        self.assertIn('### taskset -c %s ' % gpunfs.format_cpulist([a, b]), line)
        line, _ = self._cmdline(['--no-ropt-pin'])
        self.assertNotIn('taskset', line)


class PolyParsing(unittest.TestCase):
    def test_sizeopt_ropt_parsers(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, 'x.polyselect1.0-60')
            with open(f1, 'w') as f:
                f.write(SIZEOPT % '29.25' + SIZEOPT.replace('c0: 11', 'c0: 21') % '28.73')
            c = gpunfs.parse_sizeopt_file(f1)
            self.assertEqual([e for e, _ in c], [29.25, 28.73])
            self.assertEqual(c[1][1]['skew'], '140.41')
            self.assertNotIn('raw', str(c[0][1]))
            best = gpunfs.best_sizeopt([f1, f1], 5)      # duplicates removed, best first
            self.assertEqual([e for e, _ in best], [28.73, 29.25])
            raw = os.path.join(td, 'raw')
            gpunfs.write_ropt_input(best, raw)
            self.assertEqual([e for e, _ in gpunfs.parse_sizeopt_file(raw)], [28.73, 29.25])
            f2 = os.path.join(td, 'opt')
            with open(f2, 'w') as f:
                f.write('# 0-th best polynomial found\n' + ROPT % '4.850e-06' + ROPT % '5.238e-06')
            r = gpunfs.parse_ropt_output(f2)
            self.assertEqual([e for e, _ in r], [4.85e-06, 5.238e-06])
            self.assertEqual(r[0][1]['skew'], '120.5')

    def test_early_stop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            up = os.path.join(td, 'c1.upload')
            os.makedirs(up)
            plan = {'incr': 60, 'ropt_secs': 10.0, 'clients': 1, 'nrkeep': 4}
            t0 = 1000.0
            mon = gpunfs.CadoMonitor(td, os.path.join(td, 'none.log'), t0, 100.0, plan)
            clock = [t0]
            saved = gpunfs.time.monotonic
            gpunfs.time.monotonic = lambda: clock[0]
            try:
                def wu(a, es):
                    with open(os.path.join(up, 'c1.polyselect1.%d-%d' % (a, a + 60)), 'w') as f:
                        for i, e in enumerate(es):
                            f.write(SIZEOPT.replace('c0: 11', 'c0: %d' % (a + i)) % e)
                clock[0] = t0 + 5
                self.assertFalse(mon.poll())                # nothing uploaded yet
                wu(0, ['29.0', '29.1', '29.2', '29.3'])
                clock[0] = t0 + 10
                self.assertFalse(mon.poll())
                wu(60, ['28.0', '28.1', '28.2', '28.3'])
                clock[0] = t0 + 20
                self.assertFalse(mon.poll())                # < 40% of the budget
                clock[0] = t0 + 45
                self.assertFalse(mon.poll())                # no gain, but no new work unit either
                wu(120, ['27.9', '30.0'])                   # pool-of-4 mean 28.15 -> 28.05 at t=46
                clock[0] = t0 + 46
                self.assertFalse(mon.poll())
                wu(180, ['30.1'])
                wu(240, ['30.2'])
                clock[0] = t0 + 60                          # window (42, 60]: 3 work units, gain 0.10
                self.assertFalse(mon.poll())
                clock[0] = t0 + 70                          # window (49, 70]: 2 work units, no gain
                self.assertTrue(mon.poll())
                self.assertIn('early stop at 70%', mon.stop_reason)
                self.assertEqual(mon.ad_values(mon.sizeopt_files()), 5)
                mon2 = gpunfs.CadoMonitor(td, os.path.join(td, 'none.log'), t0, 100.0, plan)
                clock[0] = t0 + 89.5                        # budget - root-opt share - 1 s
                self.assertTrue(mon2.poll())
                self.assertIn('size-opt share', mon2.stop_reason)
            finally:
                gpunfs.time.monotonic = saved


FAKE_MSIEVE_SQRT = """#!/bin/sh
# fake msieve -nc3: like msieve 1.54, refuse a polynomial with a negative leading algebraic coefficient
# (gnfs/sqrt/sqrt.c) and exit 0; otherwise report no factor.  argv: -s dat -l LOG -nf FB ...
log=$4; fb=$6
echo "$log" >> calls.txt
lead=$(grep '^A' "$fb" | tail -1 | cut -d' ' -f2)
case "$lead" in
  -*) echo "commencing square root phase" > "$log"; echo "cannot handle negative leading algebraic polynomial coefficient" >> "$log" ;;
  *) echo "commencing square root phase" > "$log"; echo "no factor found" >> "$log" ;;
esac
exit 0
"""


class MsieveFb(unittest.TestCase):
    """msieve's square root refuses a negative leading algebraic coefficient (third_party/msieve/gnfs/sqrt/sqrt.c);
    CADO's polynomial has one in some runs (1 of 32 with the default budget, 29% with a small one), so msieve.fb is written with A0..Ad negated
    (R0/R1 unchanged) and an msieve refusal is reported as such, not as "sieve more".  No GPU, no msieve."""
    POS = {'n': '1001', 'Y0': '-7', 'Y1': '3', 'c0': '-11', 'c1': '12', 'c2': '0', 'c3': '-5', 'c5': '60', 'c4': '7', 'skew': '120.5'}
    NEG = dict(POS, c0='11', c1='-12', c3='5', c4='-7', c5='-60')

    def test_coeffs(self):
        self.assertEqual(gpunfs.msieve_alg_coeffs(self.POS), (['-11', '12', '0', '-5', '7', '60'], False))
        self.assertEqual(gpunfs.msieve_alg_coeffs(self.NEG), (['-11', '12', '0', '-5', '7', '60'], True))
        # the number field is unchanged: F(x, y) -> -F(x, y), so F(-Y0, Y1) = 0 mod n still holds
        n, y0, y1 = 1000003 * 999983, 123456789, 987654321
        cs = [5, -7, 11, 13, -17, -3]
        F = lambda c: sum(c[i] * pow(-y0, i, n) * pow(y1, 5 - i, n) for i in range(6)) % n
        self.assertEqual(F([-c for c in cs]), (-F(cs)) % n)

    def _run(self, td, poly):
        args = gpunfs.build_parser().parse_args(['1001', '-t', '1', '--workdir', td])
        run = gpunfs.NFSRun(1001, td, args, gpunfs.Tools(args))
        run.state.d['poly'] = dict(poly)
        return run

    def fb(self, run):
        d = {}
        with open(run.path('msieve.fb')) as f:
            for l in f:
                k, _, v = l.strip().partition(' ')
                d[k] = v
        return d

    def test_fb_writer(self):
        import tempfile
        p = {'rlim': 650000, 'alim': 800000, 'lpbr': 22, 'lpba': 23}
        for poly in (self.POS, self.NEG):
            with tempfile.TemporaryDirectory() as td:
                run = self._run(td, poly)
                run.write_msieve_inputs(p)
                d = self.fb(run)
                self.assertEqual([d['A%d' % i] for i in range(6)], ['-11', '12', '0', '-5', '7', '60'])
                self.assertEqual((d['R0'], d['R1'], d['SKEW']), ('-7', '3', '120.5'))
                self.assertEqual(d['SALPMAX'], str(2 ** 23))
                self.assertEqual(open(run.path('worktodo.ini')).read(), '1001\n')

    def test_refusal_is_reported_honestly(self):
        import tempfile
        p = {'rlim': 650000, 'alim': 800000, 'lpbr': 22, 'lpba': 23}
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, 'msieve.sh')
            with open(fake, 'w') as f:
                f.write(FAKE_MSIEVE_SQRT)
            os.chmod(fake, 0o755)
            run = self._run(td, self.NEG)
            run.tools.msieve = fake
            run.state.d['la'] = {'deps': 2}
            run.write_msieve_inputs(p)                # positive leading coefficient: the fake msieve finds no factor
            self.assertIsNone(run.square_root())
            self.assertEqual(run.state.d['sqrt']['tried'], [1, 2])
            # an msieve.fb with a negative leading coefficient (an msieve that refuses): the stage stops with the real
            # reason, not "sieve more", and the dependencies stay untried
            run.state.d['sqrt'] = {'tried': []}
            with open(run.path('msieve.fb'), 'w') as f:
                f.write('N 1001\nA0 1\nA5 -60\n')
            with self.assertRaises(gpunfs.StageError) as cm:
                run.square_root()
            self.assertIn('refused the polynomial', str(cm.exception))
            self.assertIn('negative leading', str(cm.exception))
            self.assertNotIn('sieve more', str(cm.exception))
            self.assertEqual(run.state.d['sqrt']['tried'], [])

    def test_resume_retries_dependencies_after_a_polynomial_fix(self):
        """A failed workdir has every dependency in sqrt.tried (all refused); once msieve.fb is rewritten with a
        positive leading coefficient the resumed run must try them again, but an interrupted run must not."""
        import tempfile
        p = {'rlim': 650000, 'alim': 800000, 'lpbr': 22, 'lpba': 23}
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, 'msieve.sh')
            with open(fake, 'w') as f:
                f.write(FAKE_MSIEVE_SQRT)
            os.chmod(fake, 0o755)
            run = self._run(td, self.NEG)
            run.tools.msieve = fake
            run.state.d['la'] = {'deps': 2}
            calls = lambda: open(run.path('calls.txt')).read().split() if os.path.exists(run.path('calls.txt')) else []
            # an older driver's failed run: the old (negative) msieve.fb, both dependencies "tried", no signature recorded
            with open(run.path('msieve.fb'), 'w') as f:
                f.write('N 1001\n' + ''.join('A%d %s\n' % (i, self.NEG.get('c%d' % i, '0')) for i in range(6)))
            run.state.d['sqrt'] = {'tried': [1, 2]}
            run.write_msieve_inputs(p)                          # what choose_params does on the resumed start
            self.assertIsNone(run.square_root())
            self.assertEqual(len(calls()), 2)                   # both dependencies were run again
            self.assertEqual(run.state.d['sqrt']['tried'], [1, 2])
            # same msieve.fb, interrupted after dependency 1: dependency 1 is not repeated
            run.state.d['sqrt']['tried'] = [1]
            self.assertIsNone(run.square_root())
            self.assertEqual(len(calls()), 3)
            self.assertEqual(run.state.d['sqrt']['tried'], [1, 2])
            # a changed msieve.fb (here a different bound) resets the list
            run.write_msieve_inputs(dict(p, rlim=650001))
            self.assertIsNone(run.square_root())
            self.assertEqual(len(calls()), 5)


class JobToMsieve(unittest.TestCase):
    """job_to_msieve.sh writes the same msieve.fb as the driver: A0..Ad negated, and nothing else changed, when the
    leading coefficient is negative (msieve's square root refuses it).  Synthetic .job, no GPU, no msieve."""
    JOB = """n: 6511257365182443359212512181560096922396917901804662248911332037026702990039927692761057210657723897
skew: 12080.917
%s
Y0: -29739931018448408631
Y1: 88361332714693
rlim: 650000
alim: 800000
lpbr: 22
lpba: 23
"""

    def run_script(self, coeffs):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            job = os.path.join(td, 'x.job')
            with open(job, 'w') as f:
                f.write(self.JOB % '\n'.join('c%d: %s' % kv for kv in coeffs))
            out = os.path.join(td, 'out')
            p = subprocess.run(['bash', os.path.join(REPO, 'job_to_msieve.sh'), job, out], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            with open(os.path.join(out, 'msieve.fb')) as f:
                fb = [l.split() for l in f.read().splitlines()]
            return fb, p.stderr

    def test_negative_lead_negated_everything_else_kept(self):
        # sparse (c2, c4 omitted), a coefficient beyond 64 bits, a zero given explicitly
        big = '123456789012345678901234567890123456789'
        fb, err = self.run_script([(0, '-540604323281121156818750'), (1, '32313562977812422915'), (3, '-' + big),
                                   (5, '-2160')])
        d = {l[0]: l[1] for l in fb}
        self.assertEqual([d['A%d' % i] for i in range(6)], ['540604323281121156818750', '-32313562977812422915', '0', big, '0', '2160'])
        self.assertEqual((d['R0'], d['R1'], d['SKEW']), ('-29739931018448408631', '88361332714693', '12080.917'))
        self.assertEqual((d['FRMAX'], d['SALPMAX']), ('650000', str(2 ** 23)))
        self.assertIn('negated', err)

    def test_positive_lead_unchanged_and_same_as_driver(self):
        fb, err = self.run_script([(0, '-5'), (1, '7'), (2, '0'), (3, '11'), (4, '-13'), (5, '17')])
        self.assertEqual([l[1] for l in fb if l[0].startswith('A')], ['-5', '7', '0', '11', '-13', '17'])
        self.assertNotIn('negated', err)
        # the driver's rule gives the same A lines for the negative twin
        twin = {'c%d' % i: str(-c) for i, c in enumerate([-5, 7, 0, 11, -13, 17])}
        self.assertEqual(gpunfs.msieve_alg_coeffs(twin)[0], ['-5', '7', '0', '11', '-13', '17'])
        fb2, _ = self.run_script([(i, twin['c%d' % i]) for i in range(6)])
        self.assertEqual([l[1] for l in fb2 if l[0].startswith('A')], ['-5', '7', '0', '11', '-13', '17'])


class SieveYieldModel(unittest.TestCase):
    """The sieve projection follows the yield decay with q, calibrated on the 148-digit driver
    run of 2026-12-07 (nfs_work/161479769343_*: 17 chunks q=22.0M..34.8M, 60.73M raw relations,
    7311 s of bench, sieving+filtering stage 7854 s, yield 5.2 -> 4.4 rel per unit q)."""

    def test_roundtrip(self):
        cal = gpunfs.SIEVE_Q_CAL[147]
        for r in (1e6, 30e6, 60.9e6, 150e6):
            self.assertAlmostEqual(gpunfs.sieve_rels_for_q(cal, gpunfs.sieve_q_for_rels(cal, r)) / r, 1.0, places=9)

    def test_c147_run_calibration(self):
        st = gpunfs.expected_stage_seconds(148, 8, True)
        sm = st['sieve_model']
        self.assertEqual(sm['model'], 'q-decay')
        self.assertLess(abs(st['sieve'] / 7311.0 - 1), 0.15, st['sieve'])                       # bench time
        self.assertLess(abs((st['sieve'] + st['filter']) / 7854.0 - 1), 0.15, st['sieve'] + st['filter'])  # stage
        self.assertLess(abs(sm['q_end'] / 34.77e6 - 1), 0.03, sm['q_end'])                      # q reached
        self.assertTrue(5.1 < sm['y_start'] < 5.3 and 4.3 < sm['y_end'] < 4.5, sm)              # 5.2 -> 4.4

    def test_decay_effect(self):
        cal = gpunfs.SIEVE_Q_CAL[147]
        # at constant yield the same relations need a narrower q range than with decay
        flat_q = cal['q0'] + 60.9e6 / cal['y0']
        self.assertGreater(gpunfs.sieve_q_for_rels(cal, 60.9e6), flat_q)
        # time per relation grows with the relation count (same bench time per q, falling yield)
        t1 = gpunfs.sieve_projection(gpunfs.select_row(147), 147, 30e6)['secs'] / 30e6
        t2 = gpunfs.sieve_projection(gpunfs.select_row(147), 147, 120e6)['secs'] / 120e6
        self.assertGreater(t2, t1)
        # uncalibrated rows keep the flat table model
        self.assertEqual(gpunfs.sieve_projection(gpunfs.select_row(135), 135, 50e6)['model'], 'flat')

    def test_fit_matches_run_chunks(self):
        cal = gpunfs.SIEVE_Q_CAL[147]
        chunks = [(22000000, 22302328, 1574028), (28624507, 29412732, 3703057), (34026493, 34767448, 3276544)]
        for qa, qb, rels in chunks:
            model = gpunfs.sieve_rels_for_q(cal, qb + 1) - gpunfs.sieve_rels_for_q(cal, qa)
            self.assertLess(abs(model / rels - 1), 0.03, (qa, model, rels))


class Telemetry(unittest.TestCase):
    LINE = '1905, 7001, 66, 121.50, 98, 2210, 0x0000000000000004'

    def test_throttle_decode(self):
        self.assertEqual(gpunfs.decode_throttle(0), [])
        self.assertEqual(gpunfs.decode_throttle(0x1), ['gpu_idle'])
        self.assertEqual(gpunfs.decode_throttle(0x4 | 0x20), ['sw_power_cap', 'sw_thermal'])
        self.assertEqual(gpunfs.decode_throttle(None), [])

    def test_parse_query(self):
        s = gpunfs.parse_gpu_query(self.LINE)
        self.assertEqual((s['sm_mhz'], s['mem_mhz'], s['temp_c'], s['util_pct'], s['mem_used_mib']),
                         (1905, 7001, 66, 98, 2210))
        self.assertAlmostEqual(s['power_w'], 121.5)
        self.assertEqual(s['throttle'], ['sw_power_cap'])
        na = gpunfs.parse_gpu_query('210, 405, 49, [N/A], 0, 84, [Not Supported]')
        self.assertIsNone(na['power_w'])
        self.assertIsNone(na['throttle_mask'])

    def test_other_processes(self):
        apps = gpunfs.parse_compute_apps('1234, /usr/bin/bench, 900\n77, python3, 2000\n')
        self.assertEqual(apps, [(1234, '/usr/bin/bench', 900), (77, 'python3', 2000)])
        self.assertEqual(gpunfs.other_gpu_procs(apps, {1234}), [(77, 'python3', 2000)])
        self.assertEqual(gpunfs.other_gpu_procs(apps, {1234, 77}), [])
        self.assertIn(os.getpid(), {os.getpid()} | gpunfs.descendant_pids(os.getppid()))
        child = subprocess.Popen(['sleep', '5'])
        try:
            self.assertIn(child.pid, gpunfs.descendant_pids())
        finally:
            child.kill()
            child.wait()

    def test_agg_and_tsv(self):
        import tempfile
        a = gpunfs.TelemetryAgg()
        self.assertIn('no GPU telemetry', a.summary())
        base = gpunfs.parse_gpu_query(self.LINE)
        base.update(load1=3.0, other_procs=[])
        a.add(base)
        slow = dict(base, sm_mhz=1300, throttle=['sw_power_cap', 'gpu_idle'], load1=9.0,
                    other_procs=[(77, 'python3', 1)])
        a.add(slow)
        txt = a.summary()
        self.assertIn('SM 1300-1905 MHz (mean 1602)', txt)
        self.assertIn('sw_power_cap 100% of samples', txt)
        self.assertNotIn('gpu_idle', txt)
        self.assertIn('OTHER GPU processes: python3 (pid 77)', txt)
        with tempfile.TemporaryDirectory() as d:
            t = gpunfs.Telemetry(os.path.join(d, 'telemetry.tsv'))
            t.record('sieve q=1-2', slow)
            t.record('la', base)
            with open(os.path.join(d, 'telemetry.tsv')) as fh:
                rows = fh.read().splitlines()
        self.assertEqual(rows[0].split('\t'), list(gpunfs.TELEM_COLS))
        self.assertEqual(len(rows), 3)
        f = rows[1].split('\t')
        self.assertEqual((f[2], f[3], f[10], f[12]), ('sieve q=1-2', '1300', 'sw_power_cap+gpu_idle', 'python3:77'))
        self.assertTrue(all(len(r.split('\t')) == len(gpunfs.TELEM_COLS) for r in rows))


class VramAndCleanup(unittest.TestCase):
    def test_vram_report(self):
        r = gpunfs.vram_report(300, 1900, 3175, ('3405001', '3405450', '1227.6', '306907576'), None)
        self.assertEqual(r['used_mib'], 1600)
        self.assertAlmostEqual(r['ratio'], 1600 / 3175)
        self.assertAlmostEqual(r['bytes_per_nonzero'], 1600 * 2 ** 20 / 306907576)
        self.assertIn('peak 1900 MiB', r['text'])
        self.assertIn('pre-flight estimate 3175 MiB', r['text'])
        self.assertIn('1227.6 MB', r['text'])
        r = gpunfs.vram_report(300, 250, None, None, None)     # peak below baseline: never negative
        self.assertEqual(r['used_mib'], 0)

    def test_prime_factors_of(self):
        self.assertEqual(gpunfs.prime_factors_of(2 ** 3 * 5 * 7, [7, 2, 5, 11]), [2, 2, 2, 5, 7])
        self.assertEqual(gpunfs.prime_factors_of(15, [3, 5, 5]), [3, 5])

    def test_cleanup_plan_keeps_diagnostics(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            def put(rel, size):
                p = os.path.join(d, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, 'wb') as f:
                    f.write(b'x' * size)
            big = gpunfs.CLEANUP_BIG_BYTES + 1
            for rel in ('msieve.dat', 'msieve.dat.cyc', 'msieve.dat.mat', 'alg.roots1', 'chunks/q1-2.rels',
                        'cado/huge.out', 'logs/sieve.huge.out'):
                put(rel, big if rel != 'chunks/q1-2.rels' else 10)
            for rel in ('state.json', 'console.log', 'telemetry.tsv', 'factors.txt', 'nfs.poly', 'nfs.job', 'msieve.log',
                        'sqrt.dep1.log', 'logs/nc1.1.out', 'logs/sieve.q1-2.out', 'cado/polyselect.log'):
                put(rel, 1000)
            put('msieve.log', big)      # kept whatever its size
            gone = {os.path.relpath(p, d) for p, _ in gpunfs.cleanup_plan(d)}
            self.assertEqual(gone, {'msieve.dat', 'msieve.dat.cyc', 'msieve.dat.mat', 'alg.roots1', 'chunks',
                                    'cado/huge.out', 'logs/sieve.huge.out'})


class StopProcs(unittest.TestCase):
    def test_stops_and_verifies(self):
        procs = {1: subprocess.Popen(['sleep', '60'], start_new_session=True),
                 2: subprocess.Popen(['sh', '-c', 'trap "" TERM; sleep 60'], start_new_session=True)}
        time.sleep(0.3)
        t0 = time.monotonic()
        alive = gpunfs.stop_procs(procs, term_wait=1.0, kill_wait=3.0)
        self.assertEqual(alive, [])
        self.assertTrue(all(p.poll() is not None for p in procs.values()))
        self.assertLess(time.monotonic() - t0, 6)
        for p in procs.values():          # the groups are really gone
            with self.assertRaises(ProcessLookupError):
                os.killpg(p.pid, 0)


class Recursion(unittest.TestCase):
    """An NFS split that leaves a composite part: the part goes back through
    the sanity layer and, below c90, to msieve SIQS (real msieve, CPU only)."""

    def test_composite_split(self):
        import argparse
        import tempfile
        import gmpy2
        p30a = int(gmpy2.next_prime(123456789012345678901234567890))
        p30b = int(gmpy2.next_prime(987654321098765432109876543210))
        p40 = int(gmpy2.next_prime(10 ** 39 * 3 + 12345))
        n = p30a * p30b * p40
        self.assertGreaterEqual(len(str(n)), 90)
        saved = gpunfs.NFSRun.run
        gpunfs.NFSRun.run = lambda self: [p40]          # pretend NFS split off the p40
        try:
            with tempfile.TemporaryDirectory() as wd:
                args = argparse.Namespace(dry_run=False, workdir=wd, threads=2, gpu_lock=None,
                                          no_gpu_la=False, oversieve=5.0, polyselect_budget=None,
                                          poly_from=None, target_rels=None, chunk_secs=None,
                                          keep_raw_logs=True, heartbeat=60.0)
                primes = sorted(gpunfs.Factorer(args).factor(n))
        finally:
            gpunfs.NFSRun.run = saved
            gpunfs.CON.detach_all()
        self.assertEqual(primes, sorted([p30a, p30b, p40]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
