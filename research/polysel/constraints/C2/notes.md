# C2 notes (deg g = 1 necessary?)

advisor tool was unavailable (call failed); proceeding without it.
Run python as: cd /tmp && bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 <script> args'
(cypari2 + numpy are importable by plain python3 but NOT with -I, because they live in the user site.)

## Files here
- demo_chain.py : full NFS chain with TWO QUADRATICS (Montgomery two-quadratics), imaginary quadratic fields, prime-ideal
  columns via PARI idealfactor + quadratic characters, exact square roots in both fields, X^2=Y^2 mod N, gcd.
- model.py      : Dickman-rho cost model, relative costs of pair families (my own heuristic).
- (more below as written)

## Result 1 (correctness), DONE
`demo_chain.py SEED BITS_HALF S B`:
- seed 1, 24 bits/prime: N=101636515184579=10642927*9549677, f=[2044,-2217,2180], g=[1661,2651,2359] (c0,c1,c2),
  Res(f,g)=N exactly (Res/N=1.0), 306 relations, 301 columns, 85 dependencies: 85/85 are squares in BOTH fields, 49 give a
  nontrivial gcd -> FACTOR FOUND.
- seed 2: N=232262901884191, 79/162 dependencies give factor. seed 3 (28 bits): N=3.15e16, 319/638 give factor.
- Ablation (seed 3): NCHAR=0 (no quadratic characters on either side) -> 308+169 of 640 dependencies are NOT squares
  (fail); NCHAR=3 or 40 -> 0 failures. So the second field needs exactly the same machinery the algebraic side already has
  (ideal columns + a few quadratic characters + unit/class-group obstruction handled by characters); no new ingredient.
- Identity used: X=phi_f(f'(alpha)*gamma), Y=phi_g(g'(beta)*delta); X^2=f'(m)^2 prod(a-bm), Y^2=g'(m)^2 prod(a-bm) (mod N);
  gcd(X g'(m) - Y f'(m), N). Asserted in the code for every dependency.
- Dead end noted: pari.sqrt on a rational returns a float; use sqrtint(num)/sqrtint(den). nfinit of non-monic poly gives
  [nf,c]; use omega=c2*alpha (monic x^2+c1x+c0c2).

## Key structural finding (this session)
Tiny-f ("Joux-Lercier-type": f of degree d with O(1) coefficients and a root m mod N, g = shortest vector of rank-d or
rank-(d+1) lattice) would give E*D = 2-1/d (<2) and in my model beats everything, BUT it needs a root of a fixed small
polynomial modulo N, which for composite N=pq is as hard as factoring (Rabin: sqrt of random D mod N; same for x^d - D).
In DL (prime p) it is free. So it is NOT constructible for factoring. Every constructible pair has m known explicitly:
integer m (base-m), or m=u/v with |u|,|v|~N^(1/2) (rational reconstruction: Montgomery GP w1/w0), i.e. a linear
polynomial v x - u always exists whenever m is known as a small-height rational.

## Result 1b: real quadratic fields also work
`REAL=1 demo_chain.py 1 28 600 1500`: N=2.6e16, disc(f)=463634705>0, disc(g)=677205829>0, sign columns at the two real embeddings
+ 40 Legendre characters per side (units +-eps handled by characters): 1120 dependencies, 0 non-squares, 568 give a factor.
Seed 3: 373 deps, 0 non-squares, 177 give a factor. (No Schirokauer maps used; only quadratic fields tested, rank-1 unit group.)

## Result 2: exponent algebra (my derivation; checked numerically with scipy)
ln|FG| = E ln N + D ln S, E = alpha1+alpha2 (coeff exponents), D = d1+d2 (S = sieve radius, skew 1). L[1/3] constant:
3 beta^2 = delta*beta + c/delta (c=E*D), minimise over delta -> beta^3 = 4c/9 -> constant 2*beta = 2 (4c/9)^(1/3).
Numerics: c=2 -> 1.923; c=2.5 -> 2.071; c=12/7 -> 1.827; c=5/3 -> 1.810; c=1 -> 1.526 (SNFS).
- ANY resultant-tight pair with equal coefficient sizes has E=2/D, c=2: (d,1), (2,2), (3,3), (d1,d2) all give 1.923.
  So asymptotically the second polynomial's degree is irrelevant at first order; only D matters, and only by lower-order terms.
- Resultant bound alone: c >= (d1+d2)/max(d1,d2) (<2 only if unbalanced: needs ||f|| << ||g||).
- Coxon (quoted from L1 report, p17 of arXiv:1109.6398): ||f_i|| = O(N^{(1/d)(d^2-2d+2)/(d^2-d+2)}): d=2 -> 1/4 (optimal), d=3 -> 5/24,
  d=4 -> 5/28 (printed). c_Coxon(d)=4(d^2-2d+2)/(d^2-d+2): d=2:2, d=3:2.5, ->4 as d->inf  (i.e. no better than generic lattice N^{1/(d+1)}).
- Counting heuristic for (d,1) with g=b1 x-b0: pairs (f,g) in boxes N^a1, N^a2 with a common root mod N exist only if
  a1 + d a2 >= 1 (resultant, hard) and (d+1) a1 + 2 a2 >= 1 (counting, heuristic). Min a1+a2 = 2/(d+2) at a2=d/((d+2)(d-1)),
  a1=(d-2)/((d+2)(d-1)), needs ~N^(2 a2) enumerated (b0,b1): e.g. d=5, 100 digits: 10^36 -> infeasible; "behaves like degree d+1/2".

## Result 3: cost model (model.py, sens.py), heuristic, my own
cost = sieve area + w R^2, R=2 pi(B), P=rho(uF)rho(uG), kappa = typical constant in |H| ~ kappa N^e S^d.
Relative cost of (2,2) Montgomery vs best linear base-m (kappa=.3, w=.1): 40d 0.76, 60d 1.31, 80d 2.01, 100d 2.68, 120d 4.76, 160d 14.8, 200d 34.8.
Sensitivity (kappa .1..1, w .01..1): 40d 0.76-1.00, 60d 1.12-1.50, 100d 2.7-3.1. (lp shift 2 degenerates at small size; ignore.)
(3,3) Coxon: 10.8x (60d), 14x (80-100d), 19x (120d), >45x (160d). Hypothetical tight (3,3),(3,2),(4,4): 0.4-0.9x of best linear (not constructible).
Model also reproduces degree choice: (3,1) best <=40d, (4,1) 60-100d, (5,1) >=100-120d (plausible vs practice).

## Result 4: explicit polynomials, E-like score (pairs.py, validate.py), own random composites
E-like = mean rho(uF)rho(uG) over region, skew optimised, alpha(p<=2000) included. Ratio to best linear (best of 400 m):
- 40 digits (N=2.66e39, S=6000,B=5e4): (4,1) 1.00, (2,2) 1.05, (3,1) 1.21, (5,1) 1.75.
- 45 digits (S=2e4,B=3e5): (4,1) 1.00, (2,2) 1.01, (3,1) 1.18 ; (S=1e4,B=1e5): (2,2) 1.36.
- 61 digits (N=1.16e60, S=6.3e4, B=1e6): (4,1) 1.00, (2,2) 1.36, (5,1) 1.57, (3,1) 1.77.   [model said 1.31]
- 100 digits (S=2e6,B=4e7): (4,1) 1.00, (5,1) 1.05, (2,2) 2.66, (3,1) 3.34.                  [model 2.68]
- 121 digits (S=2e7,B=4e8): (5,1) 1.00, (4,1) 1.18, (2,2) 3.43, (3,1) 4.64.                 [model 4.76]
Exact-smoothness Monte Carlo (validate.py; pure B-smooth, no large primes; P(both)=P(F)P(G) checked at 40 digits):
- 40 digits, 1.5M samples/family: P(both) (3,1) 1.73e-4 (260 hits), (4,1) 1.89e-4 (284), (5,1) 1.01e-4, (2,2) 1.97e-4 (295): (2,2)=(4,1) within +-6%.
- 61 digits, 700k samples: hits (4,1) 22, (2,2) 22, (3,1) 15, (5,1) 10: too few hits (+-25%) to resolve a 1.4x gap. Marginals: (4,1) 5e-4*.0734, (2,2) .0066*.0045.
Typical polynomial sizes at 61 digits: (4,1): |f|~1e12 (a_i ~ 1e12), |g|~1e12; (2,2): |f|=3.9e14,|g|=1.9e15; Res(f,g)=N exactly.
Mean log10|F|,|G| at 61 digits: (4,1) 30.2 / 16.2 (sum 46.4), (2,2) 23.8 / 24.4 (sum 48.2), (5,1) 32.7/14.2, (3,1) 28.5/19.2.

## Result 5: tiny-f (Joux-Lercier type) -- the lever and its barrier (tinyf.py, uses known p,q = cheating)
61 digits, E-like (best-linear base-m (4,1) = 5.69e-5): tiny-f (3,2): 1.28e-4 (2.26x BETTER than best linear), (4,3): 5.0e-5 (0.88x), (2,1): 2.2e-5, (5,4): 9.2e-6.
Res(f,g)/N = +-1 (tight). alpha(f) about +1.9 (small-coefficient f has few small roots), alpha(g) -1.3.
Barrier: needs m = root of a fixed tiny f mod N = factoring (Rabin for x^2-D; same for x^d-D). Not constructible for factoring.
In the DL setting (prime p) it is free -> this is why JL/GJL exist there. L5 says no source states the transfer to factoring.
Any (f,g) with a common root mod N and nonzero Res gives m mod N by a polynomial gcd over Z/N (or a factor), so building tiny-f pairs is at least as hard as finding a root of f mod N.

## Result 6: (c) non-monic linear g, d=4, 61 digits (nonmonic.py), 400 random (b0,b1) per scale, f = lattice vector (reducible multiples of g excluded)
b1~1e0 (b0~1e11.5): median|f|=1.2e13 (min 1.2e12), best E-like 3.9e-5
b1~1e6: median|f|=6e34 (forced by resultant: |f| >= N/|g|^4), E 2.7e-10; b1~1e11: median|f| 5.7e14, E 1.3e-5; b1~1e11.5: median|f| 6e12, E 3.0e-5;
b1~1e12: median|f| 5.6e11, min 1.8e11, E 5.8e-5 (= best base-m 5.7e-5; peak at 1e12..1e12.5: 4.7e-5..5.1e-5);
b1~1e13: E 4.3e-5; 1e13.5: 3.6e-5; 1e14: 2.9e-5; 1e15: 2.0e-5; 1e16: 1.4e-5 while median|f| stays 5.6e11 (flat) -> bigger b1 alone only enlarges G.
min over 400 samples is 3.1x smaller than median; prediction M^(1/(d+1)) = 400^(1/5)=3.3 (search gain, not structure).
Resultant bound: for b1~1e12.4, |f|>=1e11.4. My crude Kleinjung-type (non-monic, a_d small, p ~ N^(1/(d+1))) code in pairs.py was NOT competitive
(E-like 2-3x worse than base-m, a_0 ~ m) -> it lacks Kleinjung's a_{d-2} small-by-construction/search; no claim made from it.
