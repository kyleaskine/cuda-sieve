# C1 notes (common root mod N) -- working log

Started 2026-12-08. Read BRIEF.md, PROBLEM.md, lit/L5 (grep only). No prior notes existed. Advisor tool unavailable.
All code in toy/ (toynfs.py = chain: relations -> F2 nullspace -> exact sqrt in Z[alpha] (imag. quadratic, mpmath embedding,
verified exactly) / integer sqrt on rational side -> gcd). Run: bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 -I <script> args'
(run from toy/). Test inputs: own random primes (rand_prime with seeded rng), N ~ 3e6 .. 1e10.

## Lines of attack
A. Universal-ring argument: any hom scheme needs p | Res(f,g) for every p | N; common degree-k factor mod N costs v_p(Res) >= k.
B. Different images (m1 != m2): per-relation congruence lattice in Z^4, counting obstruction; rank-2 family => Moebius-equivalent to C1.
C. m' = m^k / rational function of m: Moebius (equivalent to C1 for transformed g) or no relation at all.
D. Correction factor: ratio must be a known square; only fixed units/leading coefficient qualify; else birthday ~ sqrt(N).

## Measured (toy/)
run_rat.py: f = x^2 + c0 (c0 = N - m^2, m = isqrt N), g = x - m'.  N ~ 4e9..1.2e10, B=400, (a,b) box 1000x1000.
 variant std (m'=m): nontrivial factor in 33/80, 37/80, 44/80, 28/68, 38/80 dependencies (about 1/2 as theory says), all runs recover p,q.
 variant shift (m'=m+7, rational pair reparametrised (a+7b,b)): identical result to std (same integers) -> Moebius/shift is no relaxation.
 variant other (m'=m+7 but SAME (a,b) both sides, no common root): 0/80, 0/80, 0/50 nontrivial; every gcd = 1.
 variant modp (m' = m + p, i.e. g(m')=0 only mod p): 80/80, 80/80, 27/27 dependencies give the factor p (gcd(X^2-Y^2,N)=p). But gcd(m'-m,N)=p
   already gives p without any sieving, so useless. (Seed 3 and seed 6 lacked relations; not a failure of the method.)
 raw log: out_rat.txt
run_k2.py: k=2 ring R=Z/N[t]/(t^2+c0), f = x^2+c0, g = f+N (both monic imaginary quadratics), N=3499157 (p=1423,q=2459).
 sympy resultant: Res(f,g) = N^2 exactly (checked, True).  Chain works: c0=2: 60/80 nontrivial; c0=5: 57/80 nontrivial; both give p and q.
 Yield: 1302 relations from 1.80e6 (a,b) points (c0=2), 2574 from 1.80e6 (c0=5), B=1000, same columns (~356).
run_std_N.py (k=1, same N, B=1000): 1978 relations from 3.0e4 points (6.6%) ; 4844 from 1.2e5 (4.0%) ; 8884 from 3.0e5 (3.0%).
 => at N=3.5e6 yield per searched point: k=1 about 4-6.6% vs k=2 about 0.07-0.14%: 30x to 90x worse (toy, measured, search box not tuned for k=2).
Dead ends: a "kappa is QR mod p,q" statistic is meaningless (kappa = (X/Y0)^2 always a square with known root): deleted script.

## More measured results (all by me, toy/)
resval.py: 60 random pairs (f,g) with common factor of degree k=1..4 mod p in {5,7,11,13,101}: v_p(Res(f,g)) >= deg gcd(f,g mod p) in 60/60
 (equality in the sample). So a common degree-k factor mod N forces N^k | Res(f,g): |Res| >= N^k (or 0).
 LLL (own implementation, Fractions) of coefficient lattices, d=2: k=1 {f(m)=0 mod N}: reduced sup-norms ~ N^(1/3)
 (log10: 6.3-6.7 / 13.2 / 19.7-19.9 for N~1e20/1e40/1e60); k=2 {f = lam*h mod N}: ~ N^(2/3) (12.9-13.5 / 26.3-26.4 / 39.5-40.1).
lat4.py: L = {(a,b,a',b'): a - b m1 = a' - b' m2 mod N}.  Independent random m1,m2: minima log10 = [0.2 (trivial (1,0,1,0)), 6.5, 6.5, 6.8] (N=1e20),
 [0.2,13.1,13.2,13.4] (1e40), [0.2,26.3,26.3,26.7] (1e80): all non-trivial vectors ~ N^(1/3) (0.325..0.329 * digits).
 Related roots m2 = m1+7 or (3 m1 + 5)/2: minima [0.2, 0.7, ~N^(1/2), ~N^(1/2)] -> a 2-dim small sublattice (= common root for transformed g).
run_birthday.py (d): N ~ 1.1e9..2.6e9, no common root (m'=m+7, same (a,b)).  kappa(S)=(X_S/Y_S)^2 known for every dependency S (no sqrt needed).
 Collision kappa(S1)=kappa(S2) => w^2=1 mod N, factor w.p. 1/2.  Samples to the first nontrivial collision: 22138, 26421, 22931, 32240 (after 2 trivial w=+-1 collisions), 24947;
 sqrt(N/2) = 36041, 30278, 23911, 26324, 29955 (same seed order 5,4,6,7,8).  Factor recovered in 5/5 seeds (seeds 5,4,6,7,8), cost ~ sqrt(N/2) samples (exponential).  out_birthday.txt
Not run (state honestly): non-monic g = v x - u chain (standard, published); 4-dim lattice chain at tiny N (valid by construction; counted instead).
