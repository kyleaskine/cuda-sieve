#!/usr/bin/env python3
"""Generate own random composites N = p*q (two random primes of about equal size) for c100/c110/c120.
Seed of composite i at size D is the string 'T0-cD-II'; p,q have ceil(bits/2)-ish equal size, N has exactly D digits.
Writes research/polysel/data/composites.tsv (id, digits, p, q, N, seed).  Idempotent: never overwrites existing rows.
Primes: gmpy2.next_prime of a random odd number from random.Random(seed) (probable prime, 25 MR rounds)."""
import os, random, math, sys
import gmpy2
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'composites.tsv')

def gen(D, idx):
    seed = 'T0-c%d-%02d' % (D, idx)
    rng = random.Random(seed)
    bits = int(round(D * math.log2(10) / 2))
    while True:
        ps = []
        for _ in range(2):
            x = rng.getrandbits(bits) | (1 << (bits - 1)) | (1 << (bits - 2)) | 1   # top two bits set: product has no digit-count surprises
            p = int(gmpy2.next_prime(x))
            ps.append(p)
        p, q = sorted(ps)
        if p != q and len(str(p * q)) == D:
            return seed, p, q

def main():
    have = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            if not l.startswith('#') and l.strip():
                have[l.split('\t')[0]] = l
    rows = []
    for D in (100, 110, 120):
        for i in range(24):
            cid = 'T0c%d_%02d' % (D, i)
            if cid in have:
                rows.append(have[cid]); continue
            seed, p, q = gen(D, i)
            assert gmpy2.is_prime(p, 40) and gmpy2.is_prime(q, 40)
            rows.append('%s\t%d\t%d\t%d\t%d\t%s\n' % (cid, D, p, q, p * q, seed))
    with open(OUT, 'w') as f:
        f.write('# id\tdigits\tp\tq\tN\tseed   (own random composites for T0, primes from random.Random(seed)+gmpy2.next_prime, checked is_prime 40 rounds)\n')
        f.writelines(rows)
    print(len(rows), 'rows ->', OUT)
main()
