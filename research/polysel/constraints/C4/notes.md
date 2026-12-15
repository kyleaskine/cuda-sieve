# C4 notes (integer coefficients). Agent: Sonnet 5.5. Started 2026-12-08.

Tools: python3 (WITHOUT -I; cypari2 lives in ~/.local) + cypari2 (PARI 2.17.1) + mpmath + sympy. advisor tool unavailable. No fpylll/sage.
Run rule: bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 <script>'  (scripts in this directory)
Test numbers: own random semiprimes from lib.genN(bits_each, seed) (python random.Random(seed)); not RSA, not third-party.

## Files
- lib.py   : skewed L2 Gram (gram_float/gram_int), lattice L_{a/b}={c: sum c_i a^i b^(d-i)=0 mod N}, exact SVP (Fincke-Pohst, mpmath), best_f = exact optimum over f with f(a,b)=c*N, 1<=c<=cmax by CVP in rank-d lattice g*Z[x]_{<d} (shrinking-radius branch&bound), egcd.
- e1.py    : J objective (ln||F||_s + ln||G||_s), skew search, CADO-like local descent (translations t, rotations f+delta x^j g).
- e1c/e1d/e1e/e1f/e1g.py : raw base-m vs descent vs exact. e2.py: Z[i] lattices. e3.py/e3b.py: lambda1 distribution vs volume prediction.

## BUG LOG (important)
- best_f originally returned phi scaled by s^d for skew s != 1 (Lc normalisation). Fixed in lib.py (divide by Lc*(P/Q)^d; verified ratio=1 to 1e-15 in t6.py).
  ALL outputs of e1c.py, e1d.py, e1e.py printed before the fix are INVALID (exact "gains" of 5-8 bits were this artefact). e1f.py (after fix) and e1g.py are valid.
- svp_exact + g-multiples: for g small the lattice has short reducible vectors g*x^i (f(a,b)=0); enumeration blows up -> use best_f (CVP per cofactor c=f(a,b)/N).

## Results so far (valid)
### Line A (ring): e2.py, N=60 digits, d=3,4,5, sup-norm of LLL-first vector (log10)
 d=3: Z rank4 14.36 | Z[i] with known sqrt(-1) (rank 8, det N) 7.15 | Z[i] without hom (det N^2) 14.36
 d=4: 11.82 | 5.73 | 11.82 ; d=5: 9.71 | 4.79 | 9.71   (N^{1/(d+1)} = 14.80/11.88/9.89 ; N^{1/(2d+2)} = 7.40/5.94/4.95)
 => with a ring hom O->Z/N, coefficients shrink to N^{1/(k(d+1))} but sieve is 2k-dim and norm is |F|^k: norm product per sieve point identical to Z
    (d=5: Z: 10^{2*9.71}=10^{19.4} A^6 ; Z[i]: |F|^2|G|^2 = 10^{4*4.79}=10^{19.2} A'^12, A'^4=A^2). Without hom: squared N-term, strictly worse.
### Line B (fixed g, search space)
 e3b.py (G >> N^{1/(d+1)}): empirical CDF of exact lambda1 over irreducible vectors matches P=1-exp(-V_n r^n/(2 sqrt(det M) N)) (d=4, 60 digits, 400 samples: quantile 0.02/0.05/0.10/0.25/0.50 -> predicted 0.035/0.062/0.108/0.275/0.508).
 e3.py (G ~ N^{1/(d+1)}): CDF truncated by resultant bound |f(a,b)|>=N (predicted P 2-3x too large at lower tail); cofactor c=f(a,b)/N: 63% c=1, rest 2..14.
 e1f.py (A=2^20 skew cap, correct norm): log2 of J=||F||*||G||: raw base-m at m=N^{1/(d+1)} vs descent vs exact-for-fixed-g: gap descent->exact 0.05..1.1 bit (see report).

## Valid results (after the s^d normalisation fix), all scripts in this directory
Objective J = ||F||_s * ||G||_s (skewed L2 over the normalised region), s capped at 2^44 (region needs s <= A^2, A=2^22). "exact" = best_f (CVP, cofactor c = f(a,b)/N <= cmax) = certified minimum over the c-range for that g and skew grid.
e1f (start m=N^(1/(d+1)), A=2^20): log2 J raw / descent / exact(c<=600): d=4 105.42/104.51/103.70; 105.32/104.29/104.29; 105.79/104.95/104.51.
   d=5 110.78/109.67/109.38; d=6 122.93/121.78/121.06; d=7 132.73/131.32/130.88 -> descent within 0.05..1.1 bit of exact at balanced g.
e1h (start m=N^(1/d), a_d=1; typical raw polynomial): exact at descent's g, c=1 coset only vs descent (gap in bits):
   d=4: 0,0,0,0 ; d=5: 0,1.25,1.24,0 ; d=6: 0.1..2.4 ; d=7: 0.5..1.6  (descent stalls inside its own coset more as d grows; d=4 never)
   allowing cofactor c<=30: extra 0..9 bits (d=5 seeds hit cap c=29,27); e1i d=5: c<=3000 gives 117.3/116.5/117.5 vs descent 128.3/129.7/129.3  (c* up to 1473, not saturated).
e3/e3b: lambda1 CDF = Poisson/volume law for G >> N^(1/(d+1)); truncated by resultant bound otherwise (quantiles in log).
e5 (translation slice): J(t) at fixed (f,s) is a polynomial of degree 2d+2 in t, 3 real critical points; global real-t minimum is within |t|<=18 of descent's final t=0 and equal to 0.01 bit; integer rounding costs <0.01 bit. (d=4, 3 seeds, 80 digits)
e4 (N=150 digits, d=5): GNFS exact J=164.36 bits; structured f (all d+1 coefficients ~C, g=x-m, m=(N/C)^(1/d)): J=99.1 (C=1), 125.3 (1e10), 151.7 (1e20), 162.4 (1e24); break-even C*=1e24.7 (16.5% of digits of N, theory (d-1)/(d(d+1)) = 13.3%).
   counting density of integers N<=1e150 admitting f(m)=kN with ||f||<=C: 10^-62 (C=1e10), 10^-4 (1e20), >=1 above 1e20.3; multiplier K=1e6 raises density by only K^(1/d)=16x (+1.2 in log10).
toy_chain.py: degree-2 NFS toy, non-monic f (lead coeff prime > B) from exact lattice optimum with cofactor c>=2 (f(m)=cN): trial N=134515319, f=[-1060,-233,2053], m=512, c=4 -> factor found (|S|=20, 43 kernel vectors). 3/6 trials with c=1 also succeed, other trials had too few relations in the small box (not failures of the algebra).
