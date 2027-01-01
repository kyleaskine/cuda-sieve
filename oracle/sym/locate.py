#!/usr/bin/env python3
"""Turn relation lines into "q rho a b" candidates for symcheck's ij mode.

The relation line does not carry its special-q, but it carries its factors
and the special-q divides the norm on the sq side, so the q is the one factor
of this relation that is also in the band's q list.

A q DOES NOT DETERMINE rho.  f has up to deg roots mod q, and a symmetric f
has them in pairs by construction -- q = 2000029 carries both 621866 and
1378163, which sum to q.  The first version of this mapped q -> rho with a
dict, silently kept the last root, and reported every relation as "not in the
lattice"; the tell was that it reported it for relations that AGREE, where
there is nothing to explain.  So every root of the band's q is emitted as a
candidate and the lattice solve picks the one that works.

  locate.py <qlist> <rels...>   >  a,b q rho a b     (one line per candidate)
"""
import sys
from collections import defaultdict

qs = defaultdict(list)
for ln in open(sys.argv[1]):
    t = ln.split()
    if len(t) >= 2: qs[int(t[0])].append(int(t[1]))

amb = miss = n = 0
for p in sys.argv[2:]:
    for ln in open(p):
        ln = ln.strip()
        if not ln: continue
        ab, rest = ln.split(':', 1)
        a, b = (int(x) for x in ab.split(','))
        hits = {int(x, 16) for f in rest.split(':') for x in f.split(',') if x}
        c = sorted(hits & qs.keys())
        if len(c) != 1:
            if c: amb += 1
            else: miss += 1
            continue
        n += 1
        for rho in qs[c[0]]:
            print("%d %d %d %d" % (c[0], rho, a, b))
sys.stderr.write("  %d relations, %d ambiguous (two band q divide the norm), "
                 "%d with no band q\n" % (n, amb, miss))
