"""Successive-minima proxy (LLL) of L = {(a,b,a',b') in Z^4 : a - b*m1 = a' - b'*m2 (mod N)} for independent roots vs related roots."""
import random, math, sys
from fractions import Fraction
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from resval_lll import lll_short
rng = random.Random(11)
for digits in (20, 40, 80):
    N = rng.randrange(10**(digits - 1), 10**digits) | 1
    m1 = rng.randrange(2, N); m2 = rng.randrange(2, N)
    def minima(m1, m2):
        B = [[1, 0, 1, 0], [0, 1, -m1 % N, 0], [0, 0, m2 % N, 1], [0, 0, N, 0]]
        R = lll_short(B)
        return sorted(math.log10(max(1, math.sqrt(sum(v * v for v in r)))) for r in R)
    ind = minima(m1, m2)
    sh = minima(m1, (m1 + 7) % N)
    mo = minima(m1, (3 * m1 + 5) * pow(2, -1, N) % N)   # m2 = (3 m1 + 5)/2 : small-height Moebius relation
    print(f'N~1e{digits}  log10 minima independent: {[round(v,1) for v in ind]} (N^(1/4)=1e{digits/4:.1f});'
          f' shift m2=m1+7: {[round(v,1) for v in sh]};  m2=(3m1+5)/2: {[round(v,1) for v in mo]}')
