#!/usr/bin/env python3
"""T2c: design composites T2cc100_00..23 and T2cc120_00..23 (seeds 'T2c-c100-NN', 'T2c-c120-NN') and confirmation composites
T2cf100_00..05, T2cf120_00..05 (seeds 'T2c-f100-NN', 'T2c-f120-NN').  Same recipe as T2b / T0 gen_composites: bits = round(D*log2(10)/2),
top two bits set, gmpy2.next_prime, N has exactly D digits.  Appends to research/polysel/data/composites.tsv; refuses a duplicate id, p, q or N."""
import os, random, math
import gmpy2
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'composites.tsv')


def gen(seed, D):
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
for D in (100, 120):
    for prefix, tag, n in (('T2cc%d' % D, 'c%d' % D, 24), ('T2cf%d' % D, 'f%d' % D, 6)):
        for i in range(n):
            cid, seed = '%s_%02d' % (prefix, i), 'T2c-%s-%02d' % (tag, i)
            if cid in have:
                continue
            p, q = gen(seed, D)
            assert gmpy2.is_prime(p, 40) and gmpy2.is_prime(q, 40)
            assert not ({p, q, p * q} & used), cid
            used.update([p, q, p * q])
            rows.append('%s\t%d\t%d\t%d\t%d\t%s\n' % (cid, D, p, q, p * q, seed))
with open(OUT, 'a') as f:
    f.writelines(rows)
print(len(rows), 'rows appended to', OUT)
