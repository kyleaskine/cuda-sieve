#!/usr/bin/env python3
"""Generate the gpunfs.py test numbers: products of random primes drawn with
python `secrets` and checked with gmpy2.is_prime(., 40).  Writes numbers.tsv
(name, digits, N, factors separated by '*').  Our own numbers only.
`gen_numbers.py --append 120 150 165` appends more balanced semiprimes."""
import secrets, sys
import gmpy2

def rand_prime(digits):
    while True:
        x = secrets.randbelow(9 * 10 ** (digits - 1)) + 10 ** (digits - 1)
        p = int(gmpy2.next_prime(x))
        if len(str(p)) == digits and gmpy2.is_prime(p, 40):
            return p

def semiprime(total, a):
    while True:
        p, q = rand_prime(a), rand_prime(total - a)
        if len(str(p * q)) == total:
            return [p, q]

def row_text(name, fs):
    n = 1
    for x in fs:
        n *= x
    return '%s\t%d\t%d\t%s\n' % (name, len(str(n)), n, '*'.join(map(str, fs)))

if len(sys.argv) > 2 and sys.argv[1] == '--append':
    # gen_numbers.py --append D [D ...]: add balanced semiprimes cD to numbers.tsv
    with open('numbers.tsv', 'a') as f:
        for d in map(int, sys.argv[2:]):
            f.write(row_text('c%d' % d, semiprime(d, d // 2)))
    sys.exit(0)

rows = []
p = rand_prime(30); rows.append(('prime30', [p]))
p = rand_prime(25); rows.append(('primesq', [p, p]))
p = rand_prime(12); rows.append(('primepow7', [p] * 7))
rows.append(('smallfactors', sorted([2, 2, 3, 7, 7, 101, 999983, rand_prime(40)])))
rows.append(('c80_p40p40', semiprime(80, 40)))
for d in (100, 110, 135, 183, 220):
    rows.append(('c%d' % d, semiprime(d, d // 2)))
with open(sys.argv[1] if len(sys.argv) > 1 else 'numbers.tsv', 'w') as f:
    f.write('# name\tdigits\tN\tfactors (random primes from python secrets, gmpy2.is_prime 40 rounds)\n')
    for name, fs in rows:
        f.write(row_text(name, fs))
