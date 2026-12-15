# C6 notes (exactly two polynomials). Status: finished, final report returned in the reply.

All commands run as `bash -c 'ulimit -v 8388608; exec timeout N nice -n 19 python3 <script>'` in this directory.
No GPU, no repo source read. Web: Coppersmith 1993 (Springer) redirected to a login, not read; Elkenbracht-Huizing (ir.cwi.nl) and
Pierrot ePrint 2014/641 unreachable/403, not read; BGGM14 (ar5iv 1408.0718) section 1 read through the fetch tool's summary;
KBL ePrint 2014/653 abstract read. Everything about those papers beyond that is from lit/L5 (another agent's reading) and is marked so.

## Files
- asym.py, asym1.py, asym2.py : asymptotic exponent optimisation (my own derivation, see below).
- model.py, run_big.py, run_real.py, run_t.py : finite-size heuristic cost model (exact Dickman rho, table + saddle point).
- factory_model.py : factory (shared f, per-N linear g_N of size sqrt N) cost model.
- toy_mnfs.py, toy_runs.py, toy_stats.py, toy_control.py : end-to-end toy NFS with k fields, relations -> GF(2) -> sqrt -> gcd.

## Asymptotic model (HEURISTIC, derived by me)
ln N = n, l = lnln N, d = delta (n/l)^{1/3}, A = L[alpha], B_r = L[beta_r], B_a = L[beta_a], k = L[kappa] algebraic fields sharing the rational
side x - m (lattice vectors of size W N^{1/(d+1)}, W polylog, so the norm is unchanged). Rational norm exponent 1/delta, algebraic delta*alpha+1/delta,
rho exponent -(norm exponent)/(3 beta). Relations: 2a - 1/(3 d br) - (d a + 1/d)/(3 ba) + kappa >= max(br, kappa+ba).
Cost = max(2a [rational sieve], 2a - 1/(3 d br) + kappa [tests], 2 max(br,kappa+ba) [matrix]).
Result (asym1.py, asym2.py): kappa=0 -> 1.92300 (closed form (64/9)^(1/3)=1.92300); kappa=0.05:1.9096, 0.1:1.9027, 0.125:1.90188 (optimum),
0.15:1.9027, 0.2:1.9096, 0.3:1.957, 0.5:2.207. Closed form (2(46+13 sqrt13)/27)^(1/3)=1.901884 matches to 6 digits.
Optimum parameters: alpha=beta_r=0.951, beta_a=0.826, delta=1.402, kappa=0.125. So the model reproduces both published constants.
Naive extrapolation exp(-0.0211*L1) is NOT valid (see finite model).
L1 (the L[1/3,1] exponent) = 20.6/22.8/25.9/28.5 at D=120/150/200/250 (computed). Naive ratio 0.65/0.62/0.58/0.55; k*=L[0.125] = 13/17/25/35.

## Finite model (HEURISTIC), model.py
Norms: G = 0.5 A N^{1/(d+1)}, F = 0.3 cf W A^d N^{1/(d+1)}; large primes via effective bound ln Beff = gam ln B; area 2*0.61*A^2;
columns C = pi(Br)+k pi(Ba); need relations >= 1.2 C. Cost: both-side sieve ('full') 2S+3*rel*t; Coppersmith ('copp'): S (rational sieve)
+ S*pr*k*t (t = cost of one algebraic smoothness test in sieve-point units) ; matrix w*C^2. Optimised over d, Br, Ba, A.
Checks: rho(2,3,5,10,20) correct; at D=1000..20000 digits with t=1,w=1 cost(k)/cost(1) is still >1 for all k (1.14 at k=4, 77 at k=65536 for D=1000;
1.27 at k=64, 9.4 at k=4e6 for D=20000): the o(1) terms (ln ln u corrections to u ln u) swamp the 1.1% exponent gain far beyond 250 digits.
Realistic range (cf=0.1, gam=1.2), matrix share of the both-sides baseline 11-19%, t = 1 (free algebraic test, no lattice penalty):
 w=0.002 (mat 11-14%): k=2: 0.923/0.910/0.943/0.931 at D=120/150/200/250 ; best k=3 (0.926/0.897/0.946/0.919)  -> ceiling 5-10% of the (rational-only-sieve) cost
 w=0.01 (mat 17-19%): k=2: 0.983/0.966/0.998/0.980, k=3 : 1.02/0.985/1.03/0.996 -> ceiling 0-3.4%
 w=0.1 (mat 26%): k=2: 1.08/1.03/1.08/1.06 ; w=1,5 (mat 33-41%): +14..27% for k=2.
 Test cost t (D=150, w=0.01, lattice penalty on): t=1: 0.966, t=3: 1.000, t=10: 1.097, t=30: 1.265 (k=2/k=1). D=200: 0.998,1.03,1.124,1.189.
 t=100: +30..49%; t=3000: +72..82%.  Break-even t is 1 to 3 sieve-point equivalents. One ECM/cofactor attempt costs >> that.
Note "copp k=1" is ~0.5x the 'full' baseline only because t=1 is unrealistically cheap; with t=100 copp k=1 is 0.9-2.3x the full baseline.

## Factory (HEURISTIC), factory_model.py
f fixed (coefficient size cfix), degree d; per N: need root m of f mod N (probability a random fixed quintic has a root mod p: measured 0.649 over
primes 1000..6000, theory 76/120=0.633; for N=pq both ~0.40), g_N = p x - m' with p,m' ~ sqrt N (lattice), so G ~ A sqrt N; F tiny.
Per-N cost = (list of F-smooth pairs) x t + matrix; precompute list amortised over M numbers.
cfix=5,t=3,w=0.01: factory/standard = 9.3x (D=100), 20x (120), 52x (150), 328x (200) even at M=1e9. Best d = 2.
cfix=1, t=0.01 (list element tested for 1% of a sieve point; storage ignored): M=1e3: 0.09/0.19/0.52/3.4x at D=100/120/150/200.
That scenario needs list storage 4.2e11 pairs (3.4 TB) at D=100 and 7.4e14 (5.9 PB) at D=150 (8 B each, computed): not realisable.
Asymptotic claims (quoted from KBL via lit/L3, read by another agent): L(1.211) vs L(1.526) SNFS; for GNFS Coppersmith 1.639 after precomputation
(lit/L5: "p.169"). Not checked by me.

## Toy end-to-end (MEASURED)
N=700845253=20011*35023, cubic monic fields f_i(m_i)=N, B=200, a in [-1500,1500], b<=400; 30-bit-ish. Pipeline: relations (rational and per-field parity columns, per-field sign
and 14 quadratic characters), GF(2) nullspace, rational sqrt in Z, per-field algebraic sqrt by interpolation of sign-chosen embeddings at 1500 digits, X^2=Y^2 mod N asserted, gcd.
- k=1: factor found. k=3 shared m (f_i=f_1+(ux+v)(x-m)): factor found. k=3 and 4 distinct m_i (independent pairs): factor found.
- 4 random N (25..42-bit primes): k=3 shared 4/4, k=4 distinct 4/4, k=1 2/4 (the other 2 had too few relations: 47 < 97 columns).
- Fraction of dependencies giving a nontrivial gcd (N=975155341): k=3 shared 143/264 = 54%, k=3 distinct 107/198 = 54% (heuristic 1/2).
- Control (one field only, no rational smoothness; N=700845253): 925 dependencies, 0 of them has a rational product that is a perfect square.
- The X^2=Y^2 assertion never failed (so the homomorphism argument is right for shared and distinct m_i).

## Dead ends / not done
- Could not read Coppersmith 1993 body or Elkenbracht-Huizing results tables (paywall/network). Need: E-H timing tables for 2,3,4 polynomials.
- Per-special-q pool of polynomials, duplicate-rate effect: not modelled (no duplicate data).
- Finite model is crude in constants (cf, gam, w, t); conclusions drawn only from sign/ordering over wide parameter ranges.
