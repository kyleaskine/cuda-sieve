#!/usr/bin/env python3
"""Make matched --qlist files for a symmetric job and its mirror jobs.

  mkqlists.py <job> <qmin> <nq> <outdir>

writes  <tag>.q.list   the base (q,rho) pairs
        <tag>.qe.list  their images under rho -> -rho   (if f is even)
        <tag>.qr.list  their images under rho -> 1/rho  (if f is reciprocal)

Line i of an image list is the image of line i of the base list, so the two
bands cover corresponding special-q in corresponding order.  Pairs whose image
is the pair itself (rho == 0, or rho == 1/rho) are dropped from BOTH lists:
they are their own orbit and have nothing to compare against.
"""
import sys, os, subprocess

job, qmin, nq, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
here = os.path.dirname(os.path.abspath(__file__))
tag = os.path.basename(job)[:-4]

span = qmin
pairs = []
while len(pairs) < nq:
    out = subprocess.run([sys.executable, os.path.join(here, "symroots.py"),
                          job, str(span), str(span + 40000)],
                         capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if ln.startswith("#"): continue
        q, r = map(int, ln.split())
        if r: pairs.append((q, r))
    span += 40000

c = {}
for ln in open(job):
    ln = ln.split('#')[0].strip()
    if ':' not in ln: continue
    k, v = ln.split(':', 1); k = k.strip()
    if len(k) == 2 and k[0] == 'c' and k[1].isdigit(): c[int(k[1])] = int(v.strip())
d = max(k for k in c if c[k] != 0)
cc = [c.get(k, 0) for k in range(d + 1)]
even  = all(cc[k] == 0 for k in range(1, d + 1, 2))
recip = all(cc[k] == cc[d - k] for k in range(d + 1))

base, img_e, img_r = [], [], []
for q, r in pairs:
    ne = (q - r) % q
    nr = pow(r, q - 2, q) if r else 0
    if even  and ne == r: continue
    if recip and nr == r: continue
    base.append((q, r)); img_e.append((q, ne)); img_r.append((q, nr))
    if len(base) >= nq: break

def dump(name, rows):
    with open(os.path.join(outdir, name), "w") as f:
        for q, r in rows: f.write("%d %d\n" % (q, r))
    print("%s: %d" % (name, len(rows)))

dump(tag + ".q.list", base)
if even:  dump(tag + ".qe.list", img_e)
if recip: dump(tag + ".qr.list", img_r)
