#!/usr/bin/env python3
"""T2c wrapper around the UNMODIFIED gpunfs.py driver (gpunfs.py is not edited).  Reason (found in T2c, see notes.md): msieve's square-root
phase refuses a polynomial whose leading algebraic coefficient is negative ("cannot handle negative leading algebraic polynomial coefficient"),
the driver passes CADO's polynomial through unchanged, and about 25 percent of the root-optimised polynomials have a negative leading coefficient, so
the driver's run ends at the square root with "no dependency split N".  Negating the algebraic polynomial in msieve.fb (A0..Ad -> -A0..-Ad; same
number field, same roots, same ideals; R0/R1 unchanged) fixes it: tested on a failed T2c work dir, msieve -nc3 on the existing dependency file then found the factors.
This wrapper patches NFSRun.write_msieve_inputs to do exactly that after the driver wrote msieve.fb; nothing else changes (timings are not affected).
usage: gpunfs_signfix.py <the usual gpunfs.py arguments>"""
import re, sys
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental')
import gpunfs

_orig = gpunfs.NFSRun.write_msieve_inputs


def patched(self, p):
    r = _orig(self, p)
    path = self.path('msieve.fb')
    lines = open(path).read().splitlines()
    A = {int(m.group(1)): int(m.group(2)) for l in lines for m in [re.match(r'A(\d+) (-?\d+)$', l)] if m}
    if A and A[max(A)] < 0:
        gpunfs.emit('signfix: leading algebraic coefficient A%d = %d < 0; negating A0..A%d in msieve.fb (msieve sqrt cannot handle it)' % (max(A), A[max(A)], max(A)))
        out = []
        for l in lines:
            m = re.match(r'(A\d+) (-?\d+)$', l)
            out.append('%s %d' % (m.group(1), -int(m.group(2))) if m else l)
        open(path, 'w').write('\n'.join(out) + '\n')
    return r


gpunfs.NFSRun.write_msieve_inputs = patched
if __name__ == '__main__':
    try:
        rc = gpunfs.main()
    finally:
        gpunfs.CON.detach_all()
    sys.exit(rc)
