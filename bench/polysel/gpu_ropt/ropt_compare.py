#!/usr/bin/env python3
"""Order-independent comparison of two polyselect_ropt outputs.

polyselect_ropt -t N prints one '### root-optimized polynomial k ###' block per input
candidate, in OpenMP completion order.  Key each block by its polynomial (Y1, Y0, c0..cd)
and compare the sets plus each polynomial's MurphyE line.

usage: ropt_compare.py A.out B.out   -> one line: n, identical, best E of each, max |dE|/E
"""
import re
import sys


def blocks(path):
    out = {}
    text = open(path).read()
    for blk in text.split('### root-optimized polynomial')[1:]:
        coeffs = tuple(re.findall(r'^((?:Y|c)\d+): (-?\d+)$', blk, re.M))
        m = re.search(r'MurphyE\([^)]*\)=([0-9.eE+-]+)', blk)
        if coeffs and m:
            out[coeffs] = float(m.group(1))
    return out


def main():
    a, b = blocks(sys.argv[1]), blocks(sys.argv[2])
    same = set(a) == set(b)
    rel = max((abs(a[k] - b[k]) / a[k] for k in set(a) & set(b)), default=float('nan'))
    print('n=%d/%d identical_polys=%s bestE=%.4e/%.4e max_rel_dE=%.2e only_a=%d only_b=%d' % (
        len(a), len(b), same, max(a.values(), default=0), max(b.values(), default=0), rel,
        len(set(a) - set(b)), len(set(b) - set(a))))


if __name__ == '__main__':
    main()
