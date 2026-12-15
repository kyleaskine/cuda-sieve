#!/usr/bin/env python3
"""T2b: 24 design composites T2bc110_00..23 (seed 'T2b-c110-II') and 8 confirmation composites T2bf110_00..07
(seed 'T2b-f110-II'), c110, two random primes of ~55 digits each.  Same recipe as T0's gen_composites.py (copied, because
that file runs main() on import): bits = round(D*log2(10)/2), top two bits set, gmpy2.next_prime, N has exactly D digits.
Appends to research/polysel/data/composites.tsv; never rewrites existing rows; refuses a duplicate N, p or q."""
import os, random, math
import gmpy2
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'composites.tsv')
D = 110


def gen(seed):
    rng = random.Random(seed)
    bits = int(round(D * math.log2(10) / 2))
    while True:
        ps = []
        for _ in range(2):
            x = rng.getrandbits(bits) | (1 << (bits - 1)) | (1 << (bits - 2)) | 1
            ps.append(int(gmpy2.next_prime(x)))
        p, q = sorted(ps)
        if p != q and len(str(p * q)) == D:
            return p, q


have, used = set(), set()
for l in open(OUT):
    if l.startswith('#') or not l.strip():
        continue
    f = l.rstrip('\n').split('\t')
    have.add(f[0]); used.update([int(f[2]), int(f[3]), int(f[4])])
rows = []
for prefix, tag, n in (('T2bc110', 'c110', 24), ('T2bf110', 'f110', 8)):
    for i in range(n):
        cid, seed = '%s_%02d' % (prefix, i), 'T2b-%s-%02d' % (tag, i)
        if cid in have:
            continue
        p, q = gen(seed)
        assert gmpy2.is_prime(p, 40) and gmpy2.is_prime(q, 40)
        assert not ({p, q, p * q} & used), cid
        used.update([p, q, p * q])
        rows.append('%s\t%d\t%d\t%d\t%d\t%s\n' % (cid, D, p, q, p * q, seed))
with open(OUT, 'a') as f:
    f.writelines(rows)
print(len(rows), 'rows appended to', OUT)
