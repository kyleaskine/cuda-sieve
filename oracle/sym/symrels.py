#!/usr/bin/env python3
"""Compare a symmetric job's relations with its mirror job's, under the map.

  symrels.py e|r <base.rels> <mirror.rels>

THE IDENTITY BEING TESTED.  The mirror job has the same f -- f is what is
symmetric -- and a linear polynomial composed with the involution, so

     relation (a,b) of the base job at (q,rho)
  <->relation M(a,b) of the mirror job at (q,rho')

is a bijection, and BOTH factorisations are carried across unchanged: the
algebraic one because F(M(a,b)) = F(a,b) exactly, the rational one because
G'(M(a,b)) = G(a,b) by construction.  So the whole relation line must match
after rewriting the a,b field -- not just the count, and not just the pairs.

Relations are emitted with b > 0 (pipeline.cuh negates both when b < 0), so
the image is renormalised the same way.
"""
import sys

mode, fa, fb = sys.argv[1], sys.argv[2], sys.argv[3]

def mirror(a, b, mode):
    if mode == 'e': a = -a
    else:           a, b = b, a
    if b < 0: a, b = -a, -b
    return a, b

def load(p, mode=None):
    """-> {mapped line: ORIGINAL line}, dropped.  The original is kept so a
    disagreeing relation can be located in its OWN job's q-lattice."""
    out, bad = {}, 0
    for ln in open(p):
        ln = ln.strip()
        if not ln or ln.startswith('#'): continue
        ab, rest = ln.split(':', 1)
        a, b = (int(x) for x in ab.split(','))
        if mode:
            a, b = mirror(a, b, mode)
            if b == 0: bad += 1; continue
        out["%d,%d:%s" % (a, b, rest)] = ln
    return out, bad

A, skipped = load(fa, mode)
B, _       = load(fb)
onlyA = {k: A[k] for k in A.keys() - B.keys()}
onlyB = {k: B[k] for k in B.keys() - A.keys()}
print("base relations mapped : %d%s" % (len(A), "  (%d dropped: b=0 after the map)" % skipped if skipped else ""))
print("mirror relations      : %d" % len(B))
print("only in mapped base   : %d" % len(onlyA))
print("only in mirror        : %d" % len(onlyB))
for s in list(onlyA)[:3]: print("    A-only %s" % s[:80])
for s in list(onlyB)[:3]: print("    B-only %s" % s[:80])
if len(sys.argv) > 4:          # dump the disagreements in their OWN coordinates
    for nm, d in (("A", onlyA), ("B", onlyB)):
        with open("%s.only%s" % (sys.argv[4], nm), "w") as fh:
            for v in d.values(): fh.write(v + "\n")
ok = not onlyA and not onlyB and len(A)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
