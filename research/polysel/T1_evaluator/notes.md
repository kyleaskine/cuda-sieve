# T1 evaluator prep: notes (library `scripts/eprime.py`, tests `scripts/test_eprime.py`)

Log is timestamped (UTC, machine clock, 2026-12-08). Every number in the report is from a command in this file or from
`raw/test_run_final.txt` (verbose output of `python3 -I scripts/test_eprime.py -v`, run 13:5xZ). Python is always `python3 -I`;
CPU only; no GPU touched; no file outside this track directory and the scratchpad was written.
Third-party polynomials appear only as published literature values (David-Zimmermann 2020 appendix, section 2.5) for a formula check:
no modulus is read, nothing is sieved or factored (see section 9, flagged for the coordinator).

## Update 2026-12-08 (coordinator decision, CLAUDE.md read strictly)
All coefficients and printed values of the published RSA-155 polynomial pairs were removed from `scripts/` (test, explore scripts) and `raw/`.
Checks C3-C6 (alpha, E, E' of the paper pair, including the C4 FAIL) were DELETED from `test_eprime.py`, and `explore2/3/4.py` were deleted.
The helper `paper_polys()` now returns two of our own polynomials (`c110_x1_w0/cado`, `c120_x1_w0/cado`). The checks that need only
"some pair" (C2, C7, C9) were re-run on them: `raw/test_run_final.txt` now has 14 checks, 0 FAIL.
Everything in this file that is labelled "paper pair", "paper f1/f2", C3-C6 or section 6 was obtained BEFORE this removal, is quoted once
(numbers only, no coefficients) and is no longer re-runnable from the repository. Sections 2, 3 and 5 are corrected below where the re-run changed numbers.

## 0. Pre-registration (written 2026-12-08T13:35Z, before any check was run)

Statistics and tolerances. They were not changed after seeing data. Deviations are recorded in section 8.

| id | check | statistic | PASS if |
|---|---|---|---|
| C1 | Murphy E vs CADO `score` | relative difference \|E_mine/E_cado - 1\| on >= 10 distinct polynomials from `third_party/work/polysel/runs/*` (the ones COMPARISON.md used: `cado/nfs.poly`, `best_common.poly`; sizes c100-c150), at the (area, Bf, Bg) of `psel.eval_params` for the size, plus one asymmetric setting | max over all polys and settings <= 1% |
| C2 | printed Algorithm 1 defect and fix | (a) exact Fractions: corrected DVA equals the closed form for p with simple roots; (b) Monte Carlo of Var[X_p] over random coprime (a,b), >= 3 primes, >= 4e5 samples each, on polynomials with multiple roots mod p | (a) exact equality; (b) corrected variance within 3.5 standard errors of the MC variance (SE by delta method from the sample 4th moment) for every case, and the printed variant differs by > 5 SE in at least one case |
| C3 | alpha | my alpha(f, B=2000) vs the paper's printed alpha(f1)=-6.452, alpha(f2)=-5.685 | abs difference <= 0.002 |
| C4 | paper E | E1, E2 vs 1.02e-10, 1.11e-10 (area = 2^27 Bf, Bf=30940618, Bg=17246818, skews 426112 / 608078), in the form that is closest (CADO ellipse form and area-integral rectangle form both reported) | within 1.5% each |
| C5 | paper E' ratio | E'1/E'2 at B=2000, cut 6c vs 2.47/2.28 = 1.083; at B=10000 vs 3.63/3.37 = 1.077 | within 1% of the printed ratio |
| C6 | paper E' absolute | E'1, E'2 vs 2.47e-10, 2.28e-10 at B=2000 (and the B=10000 pair) | within 5%. Expected to FAIL by about 13% (D2); the investigation of that gap is section 6 |
| C7 | speed | wall time of one `eprime(...)` at B=2000, K=1000 angles, c110-size polynomial, after import, median of 5 | < 5 s |
| C8 | smoothness function with large primes (`smooth_lp`) | (a) nlp=0 equals Dickman rho(x/ln lim) within 1e-6 relative; (b) value in [rho, 1], nonincreasing in x; (c) agrees with Monte Carlo factorisation of random 34/38/42-bit integers (lim=2^10, lpb=14, mfb=28, nlp=2) | (a),(b) hold; (c) the model/empirical ratio within [0.6, 1.6] at each of 3 sizes (first-order formulas, so only a sanity bound, not a calibration) |
| C9 | variants | (a) E' nondecreasing in the cut multiplier for the paper pair; (b) the k<0 fallback returns finite positive E' where the chi-squared fit does not exist; (c) exact-convolution law of Y has mean/variance equal to the DVA moments within 1% | all hold |

Remarks fixed in advance: E in the CADO form is `mean_i rho(uf_i) rho(ug_i)` over K=1000 angles with
x=sqrt(area*skew), y=sqrt(area/skew) (`third_party/cado-nfs/polyselect/murphyE.cpp`), no 6/pi^2 and no 1/|A|. E' uses the same
form, with rho(uf) replaced by the t-integral against the fitted law, so E' and E share a normalisation and E'/E is meaningful.

## 1. Library (what is where)

`scripts/eprime.py`, about 600 lines, numpy + scipy (+ optional cypari2 for roots mod p > 3000, appended from the user site
after the system path because `-I` hides it; without it root finding is brute force and B above about 3e4 becomes slow;
gmpy2 is not used). Conventions as CADO: f = side 1 (Bf, lpb1, lim1), g = Y1 x + Y0 = side 0 (Bg, lpb0, lim0).

| function | what |
|---|---|
| `read_poly(path)` -> `Poly(c[0..d], Y0, Y1, skew, n)` | CADO file |
| `murphy_e(poly, Bf, Bg, area, K=1000, B=2000, region='ellipse'\|'rect', coprime=False, smooth_f=None, smooth_g=None)` | Murphy E. Default is exactly CADO `score`. `region='rect'` is the area-integral form (midpoint grid on |a| <= x, 0 < b <= y), `coprime=True` multiplies 6/pi^2 |
| `eprime(poly, area, Bf, Bg, B=2000, cut=6.0, fallback='gamma'\|'clamp'\|'exact'\|'nan', law=None\|'exact', renorm=False, smooth_f=None, smooth_g=None, region=..., return_info=True)` | E'. Returns (value, info) with alpha, E[Y], Var[Y], k, lambda, Var/E, mass inside the cut, and plain E at the same B |
| `y_moments(coeffs, B)` / `prime_moments` / `dist_valuation` / `dva(coeffs, p, w, printed_defect=False)` | exact E[X_p], Var[X_p] (closed form when all roots mod p are simple, Algorithm 1/2 in Fractions otherwise) |
| `fit_law(E, Var, fallback)` | two-moment non-central chi-squared; k = 2E - Var/2, lambda = Var/2 - E; exists iff 2E <= Var <= 4E |
| `y_pdf_exact(ym, coeffs)` | density of Y as the product of the exact per-prime laws (generating functions, FFT), Gaussian smoothing sd 0.05 |
| `smooth_rho(B)`, `smooth_lp(lim, lpb, mfb, nlp)` | smoothness probability as a function of the log size x; plug into `smooth_f` / `smooth_g` |
| `sample_Y_mc(coeffs, B, n)` | direct Monte Carlo of Y (independence check) |

Variant switches (all documented in the docstrings): cut multiplier `cut` in {3,4,6,10,...}; B in {2000, 10000, 8e5 (factor-base size)}
through `B`; k<0 fallback `fallback`; exact law `law='exact'`; per-side large-prime-aware smoothness through `smooth_f`/`smooth_g`
(section 4); `renorm` divides by the law mass inside the cut (not used by the paper).

Cost (13:4xZ, this machine): `eprime` at B=2000 for a c110 polynomial 0.022 s median (limit 5 s); `y_moments` 0.01 s (B=2000), 0.02 s (1e4),
0.08 s (1e5), 0.49 s (8e5, 63k primes); `smooth_lp` table 0.13 s once per parameter set; `law='exact'` at B=2000 0.25 s, at B=8e5 43 s.

## 2. Algorithm 1 and its defect (derived independently)

Setting: X = p-adic valuation of F(a,b) for random coprime (a,b): a point of P^1(Z_p) with Haar measure (affine part probability p/(p+1),
point at infinity side 1/(p+1)), so E[X] = (p E_aff + E_proj)/(p+1), same for the second moment (Algorithm 2, as printed).
For x uniform in Z_p let f = p^v f0 with f0 primitive, W = w + v, u = v_p(f0(x)). Split by the residue r of x mod p, each class has weight 1/p.
* class with f0(r) != 0 mod p: u = 0, contributes W^2 to the second moment of Z = W + u;
* class with a simple root: u >= 1 with P(u = k) = (1 - 1/p) p^{-(k-1)}; E[u] = p/(p-1), E[u^2] = p(p+1)/(p-1)^2, so
  E[(W+u)^2] = W^2 + 2W p/(p-1) + p(p+1)/(p-1)^2, i.e. the extra over the baseline W^2 for the class is 2W/(p-1) + (p+1)/(p-1)^2 (after weight 1/p), as in the printed line 7 with w meaning the UPDATED w;
* class with a multiple root: recurse on f0(r + p x), weight 1/p, replacing the baseline: F += F_r/p - W^2/p (printed line 10, correct).
Hence the total second moment starts from W^2 = (w+v)^2 (all classes at the baseline). The printed line 3, `E, F, w <- v, w^2, w+v`,
evaluates w^2 with the OLD w, which is wrong whenever v > 0 or the call is a recursive one. The mean needs no fix (E starts at v, excludes w).
Fix: `F <- (w+v)^2`. The `printed_defect=True` flag of `dva` reproduces the printed code.

Evidence (`test_eprime.py`, output in `raw/test_run_final.txt`):
* C2a (re-run on own polynomials: c110, c120, c100, c135): 165 (polynomial, prime <= 200) pairs with simple roots: closed form q p/(p^2-1), q p/(p-1)^2 - mean^2 equals Algorithm 2 in exact Fractions, 0 mismatches. (Before removal: 164 pairs incl. the paper pair, also 0 mismatches.)
* C2a2: moments from the exact generating function (an independent recursion that does not use the moment formulas): finite-difference derivatives at s = 1 match, max abs deviation 3.5e-5 over 18 cases.
* C2b (re-run): Monte Carlo, 4,000,000 samples per case, exact p-adic sampling mod p^K (K with p^K < 2^31), 8 cases (x^2-1215 at 3, x^3-2 at 3 and 2, 9x^3+3x^2+x+4 at 3 with p | leading coefficient, x^2+4 at 2, c110 polynomial at its non-simple primes 2 and 3, c120 polynomial at 2): corrected variance within 1.7 SE in every case (max z over variance and mean 2.22, the c110 mean at p=3); the printed version is off by 927 to 4247 SE (negative variance in 6 of 8 cases). The earlier run with the paper polynomials gave max z 1.54.
* Direct Monte Carlo of Y, quoted once from the paper pair (`sample_Y_mc`, 100000 coprime pairs, |a|,b < 1e6, trial division up to 2000): f1 mean 13.514 (SE 0.021) var 45.58 against model 13.501, 45.40; f2 12.756, 37.31 against 12.733, 37.21. So the independence across primes holds at this accuracy.

## 3. Variants and where the fit breaks

Numbers labelled "paper f1/f2" or "paper pair" in this section are quoted once from the pre-removal run (no longer re-runnable). Re-run on own polynomials (c110 poly, area/Bf/Bg of psel for c110): fallback at B=300000 (k=-9.90, Var/E=5.13): E' gamma 2.2e-05, clamp 1.41e-05, exact 1.91e-05; exact-law E' 10c 9.003e-06, 25c 9.004e-06 (rel diff 4.3e-06) against fitted-law 9.292e-06, 9.293e-06; E'(c110)/E'(c120) with the fitted law: 3c 2.594, 4c 2.442, 6c 2.334, 10c 2.315 (different polynomials of different sizes at one area; shows only that the cut matters).

* Law of Y. Two-moment non-central chi-squared exists iff 2E[Y] <= Var[Y] <= 4E[Y]. Var/E[Y] for the c110 polynomial `c110_x1_w0/cado`: 3.12 (B=2000), 3.75 (1e4), 4.67 (1e5), 5.56 (8e5). Heuristic: Var[Y] ~ (ln B)^2/2 and E[Y] ~ ln B from the large primes, so Var/E grows like (ln B)/2; the fit disappears for these polynomials between B = 1e4 and 1e5 (paper f1: Var/E 3.91 at 1e4, 4.29 at 3e4). On the 18 test polynomials Var/E at B=1e4 is 3.4-3.9 (fit exists), at B=2000 2.8-3.3.
* Fallbacks when k < k_min = 1e-3 or lambda < 0: `gamma` (moment-matched gamma, shape E^2/Var, scale Var/E; default), `clamp` (k = 1e-3, lambda = E - k: mean right, variance too small), `exact` (uses the exact law), `nan`.
  Paper f1 at B=30000 (k = -2.35): E' = 5.71e-10 (gamma), 4.29e-10 (clamp), 4.62e-10 (exact law). The three differ by up to 33%, so any use at B above the fit limit needs a choice that is made once and validated against sieving.
* Exact law: product of exact per-prime laws. Check C9c: mass 1.00000, mean 13.501 (DVA 13.501), variance 45.40 (45.40).
* Fitted law against the exact law (paper f1, B=2000): P(Y > 25) 0.0585 exact, 0.0613 fit (x1.05); P(Y>30) 0.01745 vs 0.02057 (x1.18); P(Y>40) 9.99e-4 vs 1.75e-3 (x1.75); P(Y>50) 3.6e-5 vs 1.1e-4 (x3.1). f2 is nearly the same (x1.06, 1.19, 1.79, 3.3). Direct Monte Carlo agrees with the exact law (P(Y>30): 0.0177 MC, 0.01745 exact; P(Y>40): 0.0010 MC).
* Cut-off. Paper pair, E'1/E'2, ncx2 fit: 2c 0.736, 3c 0.821, 4c 0.920, 6c 1.081, 10c 1.164, 15c 1.166, 25c 1.166. Exact law: 2c 0.729, 3c 0.825, 4c 0.930, 6c 1.070, 10c 1.108, 25c 1.108. The exact law saturates by 10c (E'1: 2.513e-10 at 10c and at 25c, rel diff 1.3e-4); the fit does not (+0.2%) and its saturated value is 13% higher in E'1 than the exact law (2.859e-10 vs 2.513e-10). The paper's statement "larger bound gives worse results, most probably because the right tails do not match" is reproduced and the tail mismatch quantified above. Real sieve ratio in the paper: 26214/24715 = 1.061. At 6c the fit gives 1.081, the exact law 1.070, the unbounded exact law 1.108 (one pair only; no conclusion).
* B. E' increases strongly with B (paper f1: 2.465e-10 at B=2000, 3.629e-10 at 1e4; c110: E'/E = 1.68 at 2000, 2.05 at 1e4, 5.0 (gamma) at 8e5). It must only be compared at a fixed B and cut.

## 4. Large-prime-aware, per-side smoothness probability (`smooth_lp`)

Notation: x = ln|F(a,b)| + alpha (the shift of Murphy's heuristic: the part of F removed by primes <= 2000 acts as a reduction of the size, in E' x = ln|F| + mu with mu = c - Y), lim = factor-base bound of the side, L = 2^lpb its large-prime bound, mfb the cofactor bound (log2), all per side.
Relation-useful number on one side: n = m c, m lim-smooth and c a product of at most nlp = 2 primes in (lim, L] with c <= 2^mfb.
Heuristic density (the Dickman-type first-order count: a prime q divides a random integer with probability 1/q; the number of primes near q has density dq/ln q, so the weight of "q divides n" over a log interval is dt/t with t = ln q; the cofactor n/q is a random integer of log size x - t and lim-smooth with probability rho((x-t)/ln lim)):

    P(x) = min( 1,  rho(x/ln lim)
               + int_{ln lim}^{ln L} rho((x-t)/ln lim) dt/t
               + int int_{ln lim < t1 <= t2 <= ln L, t1+t2 <= mfb ln 2} rho((x-t1-t2)/ln lim) dt1 dt2/(t1 t2) ).

Reduction of the pair integral (derivation): put s = t1 + t2. For fixed s the constraints are t1 >= ln lim, t2 = s - t1 <= ln L (so t1 >= s - ln L), t1 <= s/2 (ordering), hence t1 in [tlo, s/2], tlo = max(ln lim, s - ln L), non-empty iff 2 ln lim <= s <= 2 ln L. Then
int dt1/(t1 (s-t1)) = (1/s)[ln(t1/(s-t1))] from tlo to s/2 = (1/s) ln((s - tlo)/tlo) =: w2(s), and the pair term is the convolution (rho_tilde * w2)(x) with w2 supported on s <= mfb ln 2. The one-prime term is the convolution with w1(s) = 1/s on [ln lim, ln L]. Both are done on a grid of step 0.01 by direct (not FFT) convolution (the FFT version has a 2e-17 noise floor that broke monotonicity at x > 110) and interpolated in log P.
Properties: nlp=0 gives rho(x/ln lim) (checked to 3.7e-7 relative, the interpolation error); nlp=1,2 add terms, P capped at 1 (it exceeds 1 only for x below about ln L, outside the useful range). Different (lim, lpb, mfb) per side are different calls, so Bf != Bg, lpb0 != lpb1 are supported by construction: `eprime(poly, area, smooth_f=smooth_lp(lim1, lpb1, mfb1), smooth_g=smooth_lp(lim0, lpb0, mfb0))`.
What it is not: the siever's real acceptance (it ignores the joint constraint between sides, the sieve-threshold approximations of `las`, cofactor splitting probability, and special-q), and it uses rho to first order, which is known to be off at small sizes.
Evidence (C8c): random integers in [2^(b-1), 2^b), lim=2^10, lpb=14, mfb=28, 1e5 samples per size, exact factorisation by trial division: empirical 0.139 / 0.0766 / 0.0401 for b = 34 / 38 / 42; model 0.156 / 0.0873 / 0.0456 (ratios 1.12 / 1.14 / 1.14); plain rho(x/ln lim) would give 0.0225 / 0.0089 / 0.0033 (ratios 0.16 / 0.12 / 0.08). So the model captures the large-prime gain (7-14x over the plain rho at lim) and overstates by 12-14%, probably the first-order rho; it is NOT calibrated. A per-size calibration factor, if needed, is a T1 question.
For the CADO parameters of c110 (lim0=1.3e6, lim1=2e6, lpb0=26, lpb1=27, mfb0=50, mfb1=52, from `third_party/cado-nfs/parameters/factor/params.c110`): P_lp(2e6, 27, 52) at x = 40, 60, 80, 100 is 0.243, 0.0278, 1.49e-3, 4.4e-5 against rho(x / ln 2^27) = 0.245, 0.0313, 2.5e-3, 1.35e-4, and rho(x / ln 2e6) = 0.080, 0.0035, 8.3e-5, 1.2e-6. The first comparison is the CADO-score choice (Bf = 2^lpb), the second the plain factor-base-bound choice. On the c110 polynomial of `c110_x1_w0/cado`: E' with rho at 2^lpb 9.06e-06, E'_lp per side 3.72e-06.

## 5. Check results (current: `raw/test_run_final.txt`, re-run after the removal, 14 checks, 0 FAIL)

PASS C1 (18 polys, 36 pairs, max dev 4.08e-5); PASS C2a (165 pairs, 0 mismatches), C2a2 (3.5e-5), C2b (max z 2.22), C2c (printed variant off by up to 4247 SE);
PASS C7 (0.020 s median, 0.024 s max); PASS C8a/b (3.7e-7, after the implementation fix of section 8), C8c (ratios 1.12, 1.14, 1.14);
PASS C9a (E' nondecreasing in the cut), C9b (finite E' for gamma, clamp, exact at B=300000 with k=-9.90), C9c (mass 1.00000, mean 12.392 vs 12.392, var 38.69 vs 38.69),
C9d (E' rho 9.057e-06, E'_lp per side 3.72e-06, side-0 params on both sides 2.158e-06), C9e (B=8e5: 0.5 s, Var/E 5.56, law gamma), C9f (rel diff 4.3e-06).

Quoted once from the pre-removal run (paper pair, not re-runnable): C3 PASS (alpha -6.4524, -5.6848 vs printed -6.452, -5.685); C4 FAIL at the pre-registered 1.5%
(CADO ellipse E 13.8% and 14.7% below the printed values, rectangle form with 6/pi^2 +1.8% and +0.2%); C5 PASS (E' ratio 1.0805 ellipse, 1.0810 rect, printed 1.0833 at B=2000; 1.0768, 1.0773, printed 1.0772 at B=1e4);
C6 PASS (E' ellipse within 0.19%/0.07% of the printed values at B=2000 and 0.02% at B=1e4; rect form +12 to +14%). That run had 20 checks, 1 FAIL (C4).

## 6. The 13% in D2's replication (quoted once from the pre-removal run; no longer re-runnable)

D2 reports E matching the paper within 1% and the E' ratio 1.082 vs 1.083, with absolute E' 13% above the paper (2.794e-10, 2.583e-10 against 2.47e-10, 2.28e-10).
Finding: the 13% is the sieve-region form, not a missing normalisation, area factor or B.
Evidence (computed with the same library code before the paper polynomials were removed; the explore2-4 scripts and checks C3-C6 no longer exist):
1. CADO's own `MurphyE` (`murphyE.cpp`) averages rho*rho over K = 1000 angles on one curve x = sqrt(area*skew) cos t, y = sqrt(area/skew) sin t (no 6/pi^2, no area integral). With this form and the paper's inputs (area = 2^27 Bf, Bf = 30940618, Bg = 17246818, skews 426112 / 608078), my E' is 2.465e-10 and 2.282e-10 at B = 2000 and 3.629e-10, 3.371e-10 at B = 10000: 0.19% / 0.07% / 0.02% / 0.02% from the printed 2.47, 2.28, 3.63, 3.37. At B = 10000 the match is at the printed 3 digits.
2. The area-integral rectangle form (|a| <= sqrt(area*skew), 0 < b <= sqrt(area/skew), midpoint grid 900x900, factor 6/pi^2) gives E' = 2.803e-10, 2.593e-10 at B = 2000: +13.7% and +13.6%, i.e. D2's number (rect/ellipse E' ratio 1.137 and 1.137 at B = 2000, 1.120 and 1.119 at B = 1e4; the same factor on both polynomials, so the ratio is unaffected, which is why D2's ratio matched).
3. Not the t-integral normalisation: the law mass inside 6c is 0.99905 (f1) and 0.99962 (f2), so dividing by it changes E' by +0.10% and +0.04%.
4. Not B: B=2000 and B=10000 both agree with the paper in the ellipse form, and in the rect form both are off by 12-14%.
5. Not the fit: the exact law gives E' 4.7% / 3.8% lower than the fit (2.350e-10, 2.196e-10); the paper's value matches the fit, so the paper used the fit with the 6c cut.
Consequence for E: the paper's printed E is NOT the CADO ellipse E. Ellipse E is 13.8% and 14.7% below it. The rect+6/pi^2 form matches within 1.8% and 0.2%. A CADO-ellipse E at an area 0.76 times the stated one matches within 0.6% at both B (descriptive fit only: scan over area factors 0.70-0.80, factor 0.76 gives 1.026e-10, 1.105e-10 at B=2000 against 1.02, 1.11; 1.034e-10, 1.121e-10 at B=1e4 against 1.03, 1.12), but no mechanism is known; the E column probably came from an older CADO revision (the paper says master f20905d4d for E, branch dist-alpha for E'), whose code I do not have. So in the paper E and E' are not in one normalisation and the implied E'/E of 2.4 and 2.05 is not meaningful. In one form E'/E is 2.80 and 2.41 (ellipse), 2.70 and 2.33 (rect). The ranking and the ratios are unaffected.
Ranking: E1/E2 = 0.9285 (ellipse), 0.9333 (rect), paper 0.919 (rounded 3 digits, +-1%): E prefers f2 by 7-8% in every form; E' prefers f1 by 8.0-8.1% (paper 8.3%); real sieve 6.1% for f1.

## 7. Timeline of commands (all from the repository root, `python3 -I`, CPU only)

* 13:34Z read AGENT_RULES, PLAN T1, D2, the paper (`pdftotext -layout`), `murphyE.cpp`, `polyselect_alpha.cpp`, `score.cpp`, `psel.py`, `COMPARISON.md`.
* 13:35Z wrote section 0 before running anything.
* `scripts/explore/explore1.py`: E vs CADO `score` on 18 polynomials x 2 files: worst deviation 2.7e-5.
* First run of the (since deleted) `explore2.py` (rect E' with a K x 2000 matrix, 700-1200 grid) was too slow (2.9e9 evaluations), stopped with TaskStop; the library then evaluated h(L) on a 1-D grid of at most 20000 points and interpolated (check: ellipse results unchanged to 4 digits).
* Test runs: `bash -c 'ulimit -v 8388608; exec timeout 580 nice -n 19 python3 -I test_eprime.py -v' > raw/test_run_final.txt` (about 20 s wall in total).
* `python3 -I` cannot import cypari2/gmpy2 (user site); the library appends the user site at the END of `sys.path` for cypari2 only. Brute-force vs pari roots for 577 primes in (3000, 8000): 0 mismatches.
* B = 8e5 (c110 FB size): `eprime` 0.5 s with gamma or clamp fallback, 43 s with `fallback='exact'` (63k primes); k = -14.4, Var/E = 5.56.

## 8. Deviations from the pre-registration, in the order they happened

1. C8a: first run failed my own 1e-6 tolerance (4.1e-6 relative) because P was interpolated linearly in P on a step 0.01 grid; the FFT convolution also showed a 2e-17 noise floor that made `v1 >= rho` fail at x > 110. I changed the implementation (interpolate log P, direct convolution), NOT the tolerance; second run: 3.7e-7, PASS. The tolerance stands.
2. C4 FAILS at the pre-registered 1.5% (rect form 1.8% on f1). The threshold was not changed. D2 reported 1.028e-10 for f1 (0.8% off); my rectangle grid (300, 700, 1500 points per side: 1.036e-10, 1.038e-10, 1.038e-10 for f1; 900 in the test: 1.038e-10) converges to 1.038e-10, so the 1% difference to D2 is theirs (quadrature or rho) or the area convention, not mine; not resolved.
3. C9f was added after the first run (exact law saturates in the cut); not pre-registered, reported as an extra.

## 9. Flag for the coordinator (resolved)

The brief asked for the paper's own check, which used the coefficient text of two published RSA-155 polynomial pairs. The coordinator decided to read
CLAUDE.md strictly. Done 2026-12-08: all such coefficients and the PAPER values are removed from `scripts/`, `raw/` and the scratchpad copies; checks C3-C6 are deleted;
`paper_polys()` returns own c110/c120 polynomials. The results already obtained (sections 3, 5, 6) are kept as numbers only, marked "quoted once, no longer re-runnable".
No modulus was ever used. Section 0 still lists C3-C6 because it is the pre-registration as written before any run.


---
# Section 'analysis c110' (T1 analysis agent, 2026-12-08 UTC clock / 2026-12-09 local)

## A0. Pre-registration (written 2026-12-08T18:00Z, before any statistic, E' value or comparison was computed; only the field names, counts of rows and the E_rank range of the measured sets were looked at)

Data: `T0_data/raw/c110.jsonl` (24 composites x 80 root-optimised candidates; 20 per composite have a measured yield: the 15 with the highest common-evaluator E (E_rank 1..15) and 5 random from the other 65).
Outcome: `yield_sec_per_urel` (T0: bench "driver wall clock" / unique relations; lower is better) on the fixed band (100000 special-q from 240000). Also `yield_unique` (higher is better). Repeat noise quoted from T0: wall differs 0.1-0.8 percent between two runs, unique relations identical (3 candidates of T0c110_00).

Evaluator parameters for all E / E' variants (same as the table's E): `psel.eval_params(110)` = area 2^23 * 240000, Bf = 2^27, Bg = 2^26 (the CADO-score choice), skew = `skew_common` of the row, K = 1000 angles, ellipse form, f = algebraic = side 1, g = linear = side 0. Library: `scripts/eprime.py` unchanged. Poly from `ropt_poly`.

Predictors (each gives a score per candidate; the pick of a composite is the measured candidate with the best score):
* P1 Murphy E: the table's column `E` (also recomputed with `eprime.murphy_e` as a check; the table value is used). Higher is better.
* P2 E': B = 2000, cut 6c, fitted non-central chi-squared law, fallback 'gamma' (not needed at B = 2000 where Var/E is 2.8-3.3 by the notes). Higher is better.
* P3 E': B = 2000, `law='exact'`, cut 10c. Higher is better.
* P4 E': B = 10000, cut 6c, fitted law, k<0 fallback = 'gamma' (moment-matched gamma). Reason fixed in advance: it keeps both the mean and the variance of Y right, while 'clamp' keeps the mean but understates the variance (and so the tail that drives E'), and 'exact' is the B=2000 exact-law question already covered by P3 and is 100x slower at large B. The notes say Var/E at B = 1e4 is 3.4-3.9, i.e. the fit exists for almost all polynomials, so the fallback should rarely trigger; I will report how often it does.
* P5 E' with per-side large-prime-aware smoothness, B = 2000, cut 6c, fitted law: `smooth_f = smooth_lp(lim=alim, lpb=lpba, mfb=mfba)`, `smooth_g = smooth_lp(lim=rlim, lpb=lpbr, mfb=mfbr)`, with the values of `gpunfs.select_row(110)`: alim = 2000000, lpba = 27, mfba = 52 (f side, side 1); rlim = 1300000, lpbr = 26, mfbr = 50 (g side, side 0); nlp = 2 (the library default). Higher is better.
* P6 size score alone: `size_exp_E` (CADO's exp_E of the size-optimised polynomial, the number the pool is ranked by; lower is better).
* P7 -alpha alone: `ropt_alpha` of the root-optimised polynomial (more negative is better).
* P8 E * exp(c * alpha), c fitted by cross-validation. Split: the 24 composites by index parity (even-index half vs odd-index half, index = suffix of the id), fit on one half, score the other, both ways. Fit: least squares of log(sec_per_urel) on a per-composite intercept, log E and alpha over all 20 measured candidates of the training composites: log spu = a_i + b1 log E + b2 alpha; the score is -(b1 log E + b2 alpha), i.e. E * exp(c alpha) with c = b2/b1. Regret of a test composite uses the c of the other half. The in-sample fit on all 24 is reported for information only.

Exploratory (reported, NOT part of the decision rule, defined here before computing): P9a = P5 at the real sieve region (area 2^(2*13-1) * 240000, logI 13 as the suite uses, instead of the CADO-parameter I = 12); P9b = P5 with the special-q size removed from the f side (x -> x - ln(290000), q on side 1); P6b = `ropt_exp_E` alone.

Statistics, per composite i over the measured candidates:
* regret_i(P) = 100 * (spu[pick] / min spu - 1) percent. Averaged over the 24 composites with the standard error sd/sqrt(24). Same on unique relations: 100 * (max unique / unique[pick] - 1).
* paired difference d_i = regret_i(P) - regret_i(P1): mean, SE (sd/sqrt(24)), t = mean/SE, and the number of composites with d_i < 0 (P beats P1), d_i = 0 (same pick or equal), d_i > 0.
* Kendall tau_b between the score and -spu over the 20 measured candidates, per composite, averaged (with SE). Also on the top 15 only as a secondary figure.
* Oracle regret of P1: regret of P1's pick against the best of the 20 (the gain a perfect predictor would have over P1 within the measured set); the spread max/min of spu among the top 15 by E; the noise floor from T0's repeats.

Coverage caveat and extra runs. E' picks are restricted to the 20 measured candidates. For each composite I compute the global best of P2, P3, P5 over all 80 root-optimised candidates and count how many are outside the measured set. Trigger for extra yield runs (fixed now): if for P2 or P3 or P5 the global best is outside the measured set in 3 or more of the 24 composites, run for ALL 24 composites the top 5 by P2 and the top 5 by P5 that are not yet measured (union, at most 10 per composite), into `raw/c110_extra_yield.jsonl` (own files only; T0's files untouched), plus one anchor re-run of the E-rank-1 candidate per composite to check that the measurement session is consistent with T0's (unique relations must be identical; wall within 1 percent), then redo everything on the union (measured + extra). Selection of extra candidates is by the scores computed before any extra run.

Decision rule (from the brief, fixed now). A predictor is 'better than E' if its mean regret is lower than P1's by at least 2 percentage points AND the mean paired difference is at least 2 standard errors below 0. 'No better' if no predictor among P2-P8 is better than P1 by 1 percentage point of mean regret. Anything in between is 'inconclusive'. Evaluated on the union table if extra runs are done, and also stated on the original table.

Sample sieving (fixed now): 'sample sieve' = the candidate's measured sec_per_urel on the full band, so the value reported is an upper bound on what a real, shorter, noisier sample would give. The best predictor = the lowest mean regret among P2-P8 on the evaluated table. For k = 2, 3, 5 the top k by that predictor (and, for comparison, the top k by P1) are taken, and the one with the smallest measured spu is picked; regret as above. Noise of a short sample: only if T0's files allow a split into disjoint q sub-bands. If they do not, I state the measurement needed.

## A1. Run log and results (2026-12-08 18:00-18:40Z; CPU only, `nice -n 19`, `ulimit -v 8388608`, one process at a time; the GPU was NOT touched in this session)

Commands (from `research/polysel/T1_evaluator`):
1. `bash -c 'ulimit -v 8388608; exec timeout 590 nice -n 19 python3 -I scripts/score_c110.py --tmax 480'` three times (resumable; 32 s per composite; 24 composites, 1920 candidates, files `raw/c110_scores/*.jsonl`). Scores computed with `eprime.py` unchanged. Check: my `murphy_e` against the table's `E`: max relative difference 4.4e-5, mean 6.2e-6 (1920 candidates).
2. `python3 -I scripts/analysis_c110.py --splits 20 --json raw/analysis_table_only.json` -> `raw/analysis_table_only.txt`.
3. `python3 -I scripts/analysis_c110_extra.py` -> `raw/analysis_extra_table_only.txt` (paired differences on unique and tau, bootstrap, baselines, modelled sample noise).
4. `python3 -I scripts/sample_noise.py` -> `raw/sample_noise.txt` (half-band samples from T0's run logs).
5. `python3 -I scripts/noise_bias.py` -> `raw/noise_bias.txt` (modelled).

Deviations from A0 (all forced by the data, thresholds untouched):
* `ropt_alpha` is None in 164 of 1920 rows (T0's log parser missed the line). P7 and P8 use `alpha_mine` = `eprime.alpha(poly, B=2000)`; where the table has `ropt_alpha` (1756 rows) the two differ by at most 0.005 (rounding of the printed value), mean 0.0025. `ropt_exp_E` is None in the same 164 rows, so the exploratory P6b was dropped.
* The extra yield runs of A0 were NOT triggered (coverage below: 0 of 24 composites for P2, P3, P5, trigger was 3). No file `raw/c110_extra_yield.jsonl` exists; no yield run was made by me. So `--union` has no data and everything below is on T0's measured set (20 per composite, 480 runs).
* Sample noise: T0 kept no relation files, so no q sub-bands; what T0's run logs allow is the per-pass split described under A4, which I added (not pre-registered, labelled).

### A2. Main table (24 composites, 20 measured each; regret = percent worse than the best measured of the composite; SE = sd/sqrt(24))
Measured, from `raw/analysis_table_only.txt`. tau = Kendall tau_b between score and -spu over the 20 (or the top 15 by E).

| pred | regret spu % (SE) | regret unique % (SE) | paired d vs P1, pts (SE) [t] | beats / ties / loses vs P1 | tau 20 (SE) | tau top15 (SE) | same pick as P1 |
|---|---|---|---|---|---|---|---|
| P1 E | 1.54 (0.49) | 2.19 (0.52) | 0 | - | 0.657 (0.020) | 0.472 (0.035) | 24 |
| P2 E' B2000 6c fit | 1.25 (0.49) | 1.50 (0.48) | -0.29 (0.66) [-0.44] | 6 / 15 / 3 | 0.764 (0.014) | 0.637 (0.024) | 15 |
| P3 E' exact law 10c | 1.60 (0.58) | 1.19 (0.42) | +0.06 (0.54) [+0.11] | 6 / 14 / 4 | 0.760 (0.015) | 0.627 (0.024) | 14 |
| P4 E' B10000 6c fit, gamma fallback | 0.76 (0.35) | 0.99 (0.41) | -0.78 (0.52) [-1.50] | 8 / 13 / 3 | 0.801 (0.018) | 0.710 (0.028) | 13 |
| P5 E' lp-aware (lim, lpb, mfb per side) | 1.24 (0.51) | 1.51 (0.49) | -0.30 (0.70) [-0.43] | 6 / 14 / 4 | 0.763 (0.014) | 0.634 (0.025) | 14 |
| P6 size score | 8.06 (1.29) | 11.44 (1.74) | +6.52 (1.28) [+5.08] | 1 / 8 / 15 | 0.333 (0.035) | 0.151 (0.044) | 8 |
| P7 -alpha | 18.19 (4.01) | 16.88 (4.46) | +16.65 (4.07) [+4.09] | 2 / 1 / 21 | 0.163 (0.033) | 0.072 (0.037) | 1 |
| P8 E exp(c alpha), 2-fold CV | 1.44 (0.47) | 1.77 (0.50) | -0.10 (0.31) [-0.32] | 2 / 20 / 2 | 0.660 (0.020) | 0.473 (0.033) | 20 |
| P9a (exploratory) P5 at logI 13 area | 1.24 (0.51) | 1.51 (0.49) | -0.30 (0.70) | 6 / 14 / 4 | 0.760 (0.014) | 0.633 (0.025) | 14 |
| P9b (exploratory) P5 with -ln q on f | 1.17 (0.48) | 1.21 (0.47) | -0.37 (0.67) | 7 / 13 / 4 | 0.762 (0.014) | 0.633 (0.025) | 13 |

P5 settings used: f (algebraic, side 1) lim 2000000, lpb 27, mfb 52; g (rational, side 0) lim 1300000, lpb 26, mfb 50 (`gpunfs.select_row(110)`), nlp 2, B 2000, cut 6c. All E' used the table's area 2^23*240000, Bf 2^27, Bg 2^26 (P1's evaluator). P4: the gamma fallback applied to 83 of 1920 candidates (4.3 percent; k <= 1e-3 at B = 10000, Var/E up to 4.42); at B = 2000 the fit existed for all 1920 (Var/E 2.63-3.84).
P8: split by index parity; fits on 12 composites: b1 = -0.8995, b2 = 0.0081, c = -0.0090; and b1 = -0.9552, b2 = 0.0049, c = -0.0051 (in-sample all 24: c = -0.0069). The alpha coefficient is tiny: E already contains alpha. Over 20 random 12/12 splits (exploratory) P8 regret: mean 1.69, sd 0.26, range 1.43-2.44.
Paired differences on other outcomes (`raw/analysis_extra_table_only.txt`): tau paired difference vs P1 (20 measured): P2 +0.107 (SE 0.015), P3 +0.103 (0.015), P4 +0.144 (0.019), P5 +0.105 (0.014), P8 +0.002 (0.005). Regret on unique relations, paired vs P1: P2 -0.70 (SE 0.56), P3 -1.01 (0.62), P4 -1.21 (0.46) [t -2.63], P5 -0.69 (0.55). Sign test (spu) P4: 8 better, 3 worse, p = 0.23. Bootstrap over composites (10000), P4 paired regret difference: mean -0.78, 95% CI [-1.84, +0.15].

### A3. What there is to gain, noise floor, coverage
* Oracle regret of P1 (what a perfect predictor gains over P1 within the measured set): 1.54 percent in sec/urel (SE 0.49), 2.19 percent in unique relations. P1 picks the best of the 20 in 13 of 24 composites; worst case 8.95 percent (T0c110_22). The measured best is among the top 15 by E in 24 of 24 composites, at E rank 1 in 13, 2 in 8 ([1x13, 2x8, 3x1, 4x2] ranks: mean 1.67, max 4).
* Baselines: a random pick among the top 15 by E is 11.45 percent (SE 0.84) worse than the best; a random pick among all 20 measured 17.81 percent (SE 1.24). So E already removes about 90 percent of the possible loss; what is left is 1.5 percent.
* Spread of sec/urel among the top 15 by E (max/min - 1) per composite: mean 25.1 percent (SE 2.6), range 11.7-65.3; sd of log spu there 5.8 percent (SE 0.37); over all 20 measured: spread 70.6 percent mean.
* Timing noise: quoted from T0 notes: repeat runs of 3 candidates differ by 0.1-0.8 percent in wall, unique relations identical (0.3 percent as in COMPARISON.md). Modelled effect on the measured regret (`raw/noise_bias.txt`, log-normal noise sd 0.15 / 0.3 / 0.5 percent on every candidate): 1.54 -> 1.54 / 1.55 / 1.57, so noise does not bias the regret.
* Coverage (the measured set = top 15 by E + 5 random of the other 65; E' picks are restricted to it). Global best over all 80 root-optimised candidates of each composite, outside the measured set: P2 0 of 24, P3 0 of 24, P5 0 of 24, P4 0 of 24, P9a/b 0 of 24. Mean E rank of the global best: P2 1.4 (max 2), P3 1.5 (max 4), P5 1.7 (max 6), P4 2.0 (max 10). Of each predictor's top 5 candidates (120 per predictor) outside the measured set: P2 0, P3 0, P5 0, P9a/b 0, P4 2 (E rank beyond 15). For contrast P6 (size score alone) has its global best outside in 4 of 24, P7 in 17 of 24. So for the E'-family the measured set covers where they want to pick; the restriction is not a material caveat for P2, P3, P5 on this table (it would be for P6/P7, which lose anyway). One more caveat: the 80 are themselves the root-optimised subset (60 best by size score + 20 random of ~3600 per composite), so "global" means among these 80, not the whole pool.

### A4. Decision rule (pre-registered) and sample sieving
* Verdict: NO BETTER. No predictor among P2-P8 lowers mean regret by 1 point (best: P4 -0.78, t -1.50; P2 -0.29, P5 -0.30, P8 -0.10, P3 +0.06; P6 and P7 are far worse). The 'better' criterion (2 points and 2 SE) cannot be met on this table at all, because the oracle regret of P1 is only 1.54 points: that is a ceiling of the test, not a finding about E'. Note that on unique relations P4 is 1.21 points better at 2.6 SE and P3 1.00 point (paired t -1.63): under 2 points, but at or above the 1-point line, so on that secondary outcome the 'no better' clause would not hold for P4. The primary outcome pre-registered is sec/urel; I report the unique-relation result as the one place where a variant is distinguishable from E.
* All E' variants (P2, P3, P4, P5, P9) raise the rank agreement with the measurement: tau +0.10 to +0.14 over E at 7 SE (20 measured), +0.16 to +0.24 on the top 15. They do not change the pick much because the pick is already within 1.5 percent of the best.
* Sample sieving, with the best predictor P4 (lowest regret among P2-P8). 'Sample' = the full-band measured spu (ideal sample): regret mean (SE): top 1: P1 1.54 (0.49), P4 0.76 (0.35); top 2: P1 0.19 (0.13), P4 0.12 (0.11); top 3: P1 0.18 (0.13), P4 0.11 (0.11); top 5: P1 0.00, P4 0.11 (0.11); top 10: both 0.00. So sampling the top 2 by E already removes 88 percent of E's regret, if the sample were exact.
* Noise of a real, shorter sample. T0's relation files are deleted, and the T0 run log has per-pass counts only (2 or 3 passes of different (logI, J) over disjoint (q, root) classes of the same q band; 1 pass in 7 of 480 runs), not q sub-bands. What it allows (`raw/sample_noise.txt`, measured): take pass 0 (about 53 percent of the (q, root) pairs, 57 percent of the sieve time) or the other passes pooled as the sample, metric = sieve seconds per RAW relation. Over the 20 candidates of a composite the sd of log(sample / full spu) is 2.4 percent (SE 0.45) for pass 0 and 2.7 percent for the rest; Kendall tau of the half-band sample with the full-band spu is 0.88 and 0.85 (SE 0.015); the two halves agree with each other at tau 0.90 (sd of log ratio 1.8 percent). This includes the difference between raw and unique counting and the class bias, so it is an upper bound for pure sampling noise at half band, and says nothing about a 5-10 percent sample. With this half-band sample the regret of 'sample the top k, take the best sample' is (mean, pass 0 sample / rest sample): P1 k=2 0.56 / 0.47, k=3 0.72 / 0.47, k=5 0.88 / 0.85; P4 k=2 0.91 / 0.71, k=3 0.91 / 0.79; P5 k=5 0.58 / 0.42; P2 k=5 0.60 / 0.42; sampling all 20: 0.94 / 0.85. All SEs 0.3-0.5, so these are not distinguishable from each other, only from top-1 by E (1.54) at about 1.5-2 SE: a half-band sample of the top 2 or 3 by E removes about half or more of the regret (1.54 to 0.47-0.88).
* MODELLED (not measured): multiplicative log-normal noise sd s on the measured spu of the top-k candidates (`raw/analysis_extra_table_only.txt` section e; regret, P1 / P4): k=2: s=1% 0.24 / 0.16, 2% 0.43 / 0.32, 3% 0.66 / 0.55, 5% 1.13 / 1.03, 8% 1.64 / 1.53; k=5: 2% 0.38 / 0.54, 5% 1.83 / 1.95, 8% 3.02 / 3.02. So a sample with noise sd of 2 percent or less keeps top-2 sampling at under 0.5 points; at 5 percent noise top-3 sampling is no better than taking E's top pick (P1 1.58, P4 1.44 against 1.54), top-2 still is (1.13 / 1.03).
* Measurement needed for the real sample noise: for 6 composites, the top 5 by P4, sieve 10 disjoint q sub-bands of 10000 q of each candidate and count unique relations per sub-band, then take the sd of the log ratio of sub-band spu between candidates as a function of sub-band length. `bench/polysel/yield.py` always starts at the row's qmin, so it would need a start option (a change outside this track, not made). About 6 x 5 x 10 runs of about 5 s (2 s start-up plus about 2.5 s sieve) = 25 minutes of GPU time. Not done here (the brief says to do it only if T0's files allow it).


---
# Section 'analysis c100' (same agent, request of the coordinator; pre-registration written 2026-12-08T19:00Z, before any c100 score or statistic was computed)

What is known when this is written: the c110 results of A1-A4 above (verdict 'no better'; P4 best at -0.78 points, t -1.5; extra runs not triggered). From the c100 table (`T0_data/raw/c100.jsonl`, `c100.READY`) I looked only at structure: 1920 rows = 24 composites x 80 root-optimised candidates, 480 with a yield (360 top15 = E_rank 1..15, 120 rand5 = E_rank >= 17), `ropt_alpha` missing in 268 rows (as at c110 I use `eprime.alpha(poly, B=2000)`), `size_exp_E` and `E` present in all.

Kept UNCHANGED from A0: the predictor definitions P1-P8 and exploratory P9a/P9b, all statistics (regret on sec/urel and unique, paired difference vs P1 with SE, Kendall tau, count of composites beating P1), the P8 fit and parity split (fit WITHIN c100 only), the cut multipliers, B values, fallback 'gamma' for P4, the coverage count and extra-run trigger (3 or more of 24 composites with the global best of P2, P3 or P5 outside the measured set; then top 5 by P2 and top 5 by P5 not yet measured, at most 10 per composite, plus an anchor re-run of the E-rank-1 candidate, under the GPU lock, into `raw/c100_extra_yield.jsonl`), the decision rule (better: mean regret lower by >= 2 points AND paired difference >= 2 SE; no better: no P2-P8 better by 1 point), and the sample-sieve definition (full-band measured spu, best predictor = lowest mean regret among P2-P8, k = 1, 2, 3, 5, 10).

Changed ONLY by the size (values of the c100 row, the size the driver uses for 100 digits):
* evaluator = `psel.eval_params(100)`: area 2^21 * 180000 = 3.7749e11 (CADO params.c100: I = 11), Bf = 2^26, Bg = 2^25.
* P5 from `gpunfs.select_row(100)`: f (algebraic, side 1) lim = alim = 800000, lpb = lpba = 26, mfb = mfba = 51; g (rational, side 0) lim = rlim = 650000, lpb = lpbr = 25, mfb = mfbr = 48; nlp 2, B 2000, cut 6c.
* P9a: real sieve region logI = 12 (suite row): area 2^(2*12-1) * 180000. P9b: special-q size removed on the f side: ln(270000) (the c100 yield band is 180000 q wide from 180000, middle about 270000).
* Yield band: 180000 q from 180000 (yield.py default for c100).

Pooled analysis (fixed now): concatenate the 24 c100 and 24 c110 composites (48). For P2, P4, P5 (and, for completeness, P3 and P8) report the pooled mean regret and SE, the pooled paired difference vs P1 (mean, SE = sd/sqrt(48), t), and the number of composites beating P1, applying the same decision rule with 48 composites. The pooled decision uses sec/urel regret; unique-relation regret is reported as secondary. No predictor, parameter or rule is chosen using c100 outcomes.

## B1. c100 results and pooled c100+c110 (2026-12-08 19:00-19:40Z; same CPU limits; no GPU, no yield runs)
Commands: `T1_SIZE=100 bash -c 'ulimit -v 8388608; exec timeout 590 nice -n 19 python3 -I scripts/score_c110.py --tmax 450'` (twice, resumable; 24 composites x 80); `T1_SIZE=100 python3 -I scripts/analysis_c110.py --splits 20 --json raw/analysis_c100.json` -> `raw/analysis_table_only_c100.txt`; `T1_SIZE=100 python3 -I scripts/analysis_c110_extra.py` -> `raw/analysis_extra_c100.txt`; `python3 -I scripts/pooled.py` -> `raw/pooled_c100_c110.txt`. (`scripts/*c110*` are size-parametrised by the environment variable T1_SIZE, default 110; the c110 numbers were re-run and unchanged.)
Checks: my E equals the table E on all 1920 c100 candidates (max rel. diff 5.0e-5); the B=10000 gamma fallback applied to 129 of 1920 (6.7%); the B=2000 fit existed for all.
c100 table (24 composites): P1 regret 1.88 (SE 0.69) spu, 2.52 (0.91) unique; P2 0.90 (0.50) paired -0.98 (0.52) [t -1.87], 7/15/2; P3 0.90 (0.50) identical picks to P2; P4 0.85 (0.44), paired -1.03 (0.82) [-1.25], 7/13/4; P5 1.06 (0.55), -0.82 (0.51) [-1.61], 6/16/2; P6 8.12 (1.40); P7 11.58 (2.36); P8 1.54 (0.63), -0.34 (0.36); P9a 0.57 (0.29), -1.31 (0.68) [-1.92]; P9b 0.90 (0.50). Kendall tau (20): P1 0.670, P2 0.745, P3 0.739, P4 0.758, P5 0.748, P8 0.668. Oracle regret of P1: 1.88; spread max/min-1 among the top 15 by E: 32.1% (SE 5.1); measured best is in the top 15 by E in 24/24 composites. Coverage: global best of P2, P3, P4, P5, P9a, P9b outside the measured set in 0/24 (top 5 outside: P2 3, P3 2, P4 8, P5 4 of 120); extra-run trigger (>= 3) not fired, no extra runs. Verdict by the pre-registered rule: inconclusive (P4 gain 1.03 pts >= 1 point but t = -1.25 and < 2 points; P2/P3 gain 0.98 at t -1.87).
Pooled (48 composites, `raw/pooled_c100_c110.txt`), regret spu mean (SE), paired d vs P1 (SE) [t], beats/ties/loses: P1 1.71 (0.42); P2 1.07 (0.35), -0.64 (0.42) [-1.52], 13/30/5; P3 1.25 (0.38), -0.46 (0.38), 13/29/6; P4 0.81 (0.28), -0.90 (0.48) [-1.88], 15/26/7; P5 1.15 (0.37), -0.56 (0.43) [-1.31], 12/30/6; P8 1.49 (0.39), -0.22 (0.24), 4/41/3. Unique-relation paired d: P2 -1.02 (0.44) [-2.28], P3 -1.17 (0.46) [-2.54], P4 -1.19 (0.52) [-2.30], P5 -0.83 (0.41) [-2.01]. Pooled decision on spu: none better (needs 2 points; max 0.90 for P4) and no P2-P8 variant reaches 1 point: 'no better'. On unique relations P2, P3, P4 pass 1 point at 2.3-2.5 SE but not 2 points.

---
# Section 'analysis c120' (pre-registration written 2026-12-09T00:55Z (machine clock, UTC) before any c120 score or statistic was computed)

Known when this is written: c110 and c100 results (A1-A4, B1: all E' variants rank better than E by tau +0.07 to +0.14, paired regret gain vs E 0.3-1.0 points on sec/urel, none significant alone; pooled c100+c110 P4 -0.90 (SE 0.48), verdict 'no better' on sec/urel, 'between 1 and 2 points at 2.3-2.5 SE' on unique relations). From `T0_data/raw/c120.jsonl` I looked only at structure: 1440 rows = 24 composites x 60 root-optimised candidates (40 best by size score + 20 random), 480 with a yield (360 top15, 120 rand5; E_rank <= 15 and >= 16), `ropt_alpha` missing in 95 rows (I use `eprime.alpha(poly, B=2000)` as before), `E` present in all.

Kept UNCHANGED: all predictor definitions P1-P8, P9a/b, statistics, cut values, B values, 'gamma' fallback, P8 parity split fitted within c120 only, coverage count, extra-run trigger (3 or more of 24 composites with the global best of P2, P3 or P5 outside the measured set; here 'global' = among the 60 root-optimised candidates), the decision rule, the sample-sieve definition.
Changed ONLY by size (c120 row of `gpunfs.select_row(120)` and `psel.eval_params(120)`): area 2^23*600000 (CADO params.c120 I = 12), Bf = 2^28, Bg = 2^27; P5: f (algebraic) lim 3400000, lpb 28, mfb 54; g (rational) lim 2500000, lpb 27, mfb 52; P9a: real region logI = 13 (area 2^25*600000); P9b: ln(650000) removed on the f side (band 100000 q from 600000).
Outcome: the coordinator and T0 say `yield_unique` is the primary yield at c120 and sec_per_urel is noisy (T0 repeat wall differences 0.6-1.8% at c120). I therefore report BOTH outcomes for every statistic, as at c100/c110, and apply the unchanged decision rule to each separately (threshold: 2 points and 2 SE for 'better', 1 point for 'no better'); the sec/urel verdict is the pre-registered one, the unique-relation verdict is added because of this note. I will not choose between the two after seeing results: both are reported in the pooled table.
Pooled: all 72 composites (c100+c110+c120) and c120 alone, for P2, P3, P4, P5, P8 (paired difference vs P1, SE, t, beats/ties/loses), same rule, on both outcomes. Extra yield runs only if the trigger fires.

## C1. c120 results and pooled over 72 composites (2026-12-09, after the pre-registration above; CPU only, nice -n 19, one process at a time, no GPU, no yield runs, nothing committed)
Commands: `T1_SIZE=120 bash -c 'ulimit -v 8388608; exec timeout 590 nice -n 19 python3 -I scripts/score_c110.py --tmax 420'` (twice; 24 composites x 60 candidates, about 25 s per composite); `T1_SIZE=120 python3 -I scripts/analysis_c110.py --splits 20 --json raw/analysis_c120.json` -> `raw/analysis_table_only_c120.txt` (its coverage lines say 'all 80'; at c120 it is all 60); `T1_SIZE=120 python3 -I scripts/analysis_c110_extra.py` -> `raw/analysis_extra_c120.txt`; `python3 -I scripts/pooled.py` -> `raw/pooled_all.txt` (rewritten: prints c100+c110 as before, c100+c110+c120, c120 alone, per-size lines, both outcomes and the decision rule on each); `T1_SIZE=120/110 python3 -I scripts/noise_bias.py` -> `raw/noise_bias_all.txt`.
Checks: my E equals the table E on all 1440 candidates (max rel. diff 3.3e-5); at B=2000 the fit existed for all; B=10000 gamma fallback applied to 27 of 1440 (1.9%).

c120 table (24 composites; regret = percent worse than the best of the 20 measured; mean (SE)):
| pred | regret spu | regret unique | paired d spu (SE) [t] | b/=/w | paired d unique (SE) [t] | tau of 20 (SE) |
|---|---|---|---|---|---|---|
| P1 E | 0.88 (0.47) | 1.56 (0.71) | - | - | - | 0.730 (0.019) |
| P2 | 0.61 (0.28) | 0.84 (0.25) | -0.27 (0.57) [-0.47] | 3/17/4 | -0.72 (0.79) [-0.91] | 0.795 (0.013) |
| P3 | 0.55 (0.28) | 0.76 (0.24) | -0.33 (0.56) [-0.59] | 3/18/3 | -0.80 (0.78) [-1.03] | 0.798 (0.016) |
| P4 | 0.51 (0.27) | 0.61 (0.24) | -0.36 (0.58) [-0.63] | 5/14/5 | -0.95 (0.79) [-1.20] | 0.839 (0.011) |
| P5 | 0.52 (0.28) | 0.67 (0.20) | -0.36 (0.56) [-0.65] | 3/18/3 | -0.89 (0.76) [-1.18] | 0.800 (0.011) |
| P6 size | 7.79 (1.18) | 9.44 (1.55) | +6.92 (1.26) [+5.51] | 1/3/20 | +7.88 (1.68) | 0.377 (0.039) |
| P7 -alpha | 24.38 (7.52) | 24.62 (7.81) | +23.51 (7.60) | 2/0/22 | +23.06 (7.96) | 0.102 (0.039) |
| P8 CV | 1.00 (0.44) | 1.38 (0.46) | +0.13 (0.57) [+0.22] | 1/21/2 | -0.18 (0.75) | 0.743 (0.016) |
| P9a | 0.52 (0.28) | 0.67 (0.20) | -0.36 (0.56) | 3/18/3 | -0.89 (0.76) | 0.798 (0.011) |
| P9b | 0.61 (0.28) | 0.84 (0.25) | -0.27 (0.57) | 3/17/4 | -0.72 (0.79) | 0.793 (0.013) |
P5 values: f lim 3400000, lpb 28, mfb 54; g lim 2500000, lpb 27, mfb 52. P8 fits (within c120): c = -0.0047 and -0.0119; 20 random splits: mean regret 0.80, sd 0.14.
Room to gain: oracle regret of P1 0.88 (spu), 1.56 (unique); E picks the measured best in 19 of 24 composites (spu); the measured best is in the top 15 by E in 24/24, E rank 1 in 19 (mean 1.25, max 3); spread max/min-1 of spu among the top 15 by E 22.6% (SE 1.4), sd of log spu 5.6%; random pick in the top 15 is 11.8% worse than the best. Coverage (60 candidates): global best of P2, P3, P4, P5, P9a/b outside the measured set in 0/24; top 5 outside: P2 0, P3 0, P4 0, P5 1, P9a 1 of 120. Extra-run trigger (3 or more) not fired: no extra runs. Tau paired gain over E: P2 +0.065, P3 +0.068, P4 +0.108, P5 +0.070 (4.9-7.1 SE); P8 +0.013.
c120 verdict: 'no better' on both outcomes (largest gain: P4 0.36 pts on spu, 0.95 pts on unique at t 1.2).
Sample sieving at c120 (full-band sample): top 2 by E 0.03, top 3 by E 0.00; P4 top 1 0.51, top 2 0.13, top 3 0.00.
Timing noise at c120: T0's repeat pairs differ by 0.6-1.8% in wall (c110: 0.4-0.8%); modelled bias of the measured P1 regret from per-run noise sd 1% / 2%: 0.88 -> 0.94 / 1.19 at c120 (1.54 -> 1.68 / 2.08 at c110). So the spu regret is mildly inflated at c120 if noise is at that level, and the unique-relation regret (no timing) is the cleaner outcome there.

Pooled (`raw/pooled_all.txt`), paired difference vs P1, mean (SE) [t]; spu | unique:
| set | P2 | P3 | P4 | P5 | P8 |
|---|---|---|---|---|---|
| c100+c110 (48) | -0.64 (0.42) [-1.5] \| -1.02 (0.44) [-2.3] | -0.46 (0.38) \| -1.17 (0.46) [-2.5] | -0.90 (0.48) [-1.9] \| -1.19 (0.52) [-2.3] | -0.56 (0.43) \| -0.83 (0.41) [-2.0] | -0.22 (0.24) \| -0.75 (0.34) |
| c100+c110+c120 (72) | -0.51 (0.34) [-1.53] \| -0.92 (0.39) [-2.33] | -0.42 (0.31) [-1.33] \| -1.05 (0.40) [-2.62] | -0.72 (0.37) [-1.94] \| -1.11 (0.43) [-2.58] | -0.49 (0.34) [-1.46] \| -0.85 (0.37) [-2.30] | -0.10 (0.24) \| -0.56 (0.33) |
| c120 (24) | -0.27 (0.57) \| -0.72 (0.79) | -0.33 (0.56) \| -0.80 (0.78) | -0.36 (0.58) \| -0.95 (0.79) | -0.36 (0.56) \| -0.89 (0.76) | +0.13 (0.57) \| -0.18 (0.75) |
Pooled-72 mean regret spu: P1 1.43 (0.32), P2 0.92 (0.25), P3 1.01 (0.27), P4 0.71 (0.20), P5 0.94 (0.26), P8 1.33 (0.30); unique: P1 2.09 (0.42), P2 1.18, P3 1.05, P4 0.98, P5 1.24, P8 1.53. Beats/ties/loses vs P1 (spu), 72: P2 16/47/9, P3 16/47/9, P4 20/40/12, P5 15/48/9, P8 5/62/5; (unique) P2 17/47/8, P3 18/47/7, P4 23/40/9, P5 17/48/7. Tau: P1 0.686, P2 0.768, P3 0.766, P4 0.799, P5 0.770.
Pooled decision (unchanged rule): no predictor reaches 2 points on either outcome. On sec/urel the largest gain is P4 0.72 pts (z 1.94): 'no better'. On unique relations P3 1.05 and P4 1.11 pts (z 2.6) are above the 1-point line and P2 0.92, P5 0.85 below it: 'inconclusive' (neither 'better' nor 'no better'); c120 alone is 'no better' on both outcomes.

Corrections / qualifications of earlier sections (no earlier number was wrong; wording changes):
* B1 said that on unique relations P2, P3, P4 pass 1 point at 2.3-2.5 SE (c100+c110). That holds for those 48 composites; with c120 added P2 falls to 0.92 and only P3 and P4 stay above 1 point. The size trend is a smaller gain at c120 (0.3-0.4 pts spu, 0.7-1.0 unique, none significant alone), as the oracle regret of E is also smaller there (0.88).
* A0/A4 quoted timing noise as 0.3%; that is the c110 value. At c120 T0's repeats differ by up to 1.8%, see the modelled bias above.
