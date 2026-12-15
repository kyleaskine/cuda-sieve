# T4 notes: region reconciliation (C5 34% vs D4 3%). Analytic only, no GPU, no siever.
Agent: Sonnet 5.5. Started 2026-12-09. All commands CPU, `bash -c 'ulimit -v 8388608; exec timeout <s> nice -n 19 python3 -I <script>'`, cwd = this dir.

## PRE-REGISTRATION (written before any outcome of my own code was seen)
Quoted numbers I have seen before registering (from files, not mine): C5 says best rectangle yields 0.774-0.782 of the level-set optimum per unit
area at equal area (deg-5 random GNFS poly, c100, B=1e9, no large primes, signed a via theta in (0,pi), b>=1); D4 says the best level set needs
0.969-0.974 of the best rectangle's area at equal yield (SNFS x^5+2 and 4x^5+1, Silverman G=u^-u v^-v, k=1e6, no alpha, no LP).
Final question, statistic and threshold:
* Polynomials: third_party/work/polysel/runs/c110_x3_w0/cado/nfs.poly and runs/c135_x1_w1/cado/nfs.poly (the CADO outputs), plus c100/c120 as extra points.
* Yield density D(a,b) = P_F(a,b) * P_G(a,b), own Dickman code, own alpha code (primes < 2000, root count mod p incl. projective root).
  Main model M0: P = rho((ln|N|+alpha)/ln B), B = lim of the driver row (gpunfs.py _ROWS). Variants: M1 = rho with B=2^lpb; M2 = one large prime
  per side up to 2^lpb, P = rho(u)+int_1^T rho(u-t)/t dt.
* Region family (a,b), a signed, b>=1: (a) skewed rectangle |a|<=A, 1<=b<=B, best aspect at fixed area S; (b) superlevel set {D>=lambda} of area S.
* Statistic: Y_rect/Y_level at equal area S (yield = integral of D over region, per unit area), equivalently area saving at equal total yield.
  S is set so that the modelled relation count (M2 with the 6/pi^2 coprime density) matches the driver row target; also shown at S/10 and 10 S.
* Lattice-friendly: per special-q (alg side, q at the middle of the row's q range, all roots), basis reduced with the skew weighting, (i,j) rectangle
  I x I/2 as in the driver row; compare (1) that rectangle, (2) best rectangle over aspect and per-q skew, (3) superlevel set of D_q in (i,j) at equal
  point count. Statistic: R_q = Y(best (i,j) rectangle) / Y(level set), mean over q and roots with standard error, and number of (q,root) pairs
  with R_q < 0.9. Clarification written before the per-q numbers were computed (2026-12-09): the per-q baseline is the best-aspect rectangle at equal lattice points; I report level/best-rect, ellipse/level, and FK/level, and the "fraction surviving" as (ellipse - rect)/(level - rect).
* Decision rule (from the brief, unchanged): reconciled gain at equal area for realistic polynomials < 10 percent -> "kill"; otherwise name one siever measurement.
  "Gain" = Y_level/Y_rect - 1 at equal area for the CADO polynomial under M2, and the same after the lattice-friendly restriction.

## Log (all commands from this directory; every number below was computed in this session)
* t4lib.py (own Dickman rho with asserts rho(2),rho(3),rho(5); LP tables; exact-valuation alpha; polar ray machinery). Own alpha check:
  `python3 -B scripts/t4_alpha_check.py` -> alpha_F -6.128 (proj -1.927) alpha_G 0.571 for the CADO c110 poly; CADO log prints -6.13 (proj -1.93).
  Own Murphy E(Bf=1.342e8,Bg=6.711e7,area=2.013e12) = 6.006e-6 vs the file's 6.009e-6. (The simple alpha formula, simple roots only, gives -2.6: wrong for
  primes with several roots; C5's e4_setup_poly.py uses that simple formula. C5's alpha_f=-0.17 for its poly; exact-valuation alpha is -1.15.)
* Reproduction of D4 with my polar code: `t4_d4_repro.py a|b` -> level/best-rect area at equal yield 0.9673 (4x^5+1), 0.9701 (x^5+2); D4 quotes 0.969-0.974. OK.
* Reproduction of C5 with my polar code: `t4_c5_repro.py 0.004 0.002 0.001` -> rect/level per area 0.756-0.770 (C5 quotes 0.774-0.782, 0.767 with its finer grid);
  `t4_c5_saving.py` -> area saved at equal yield 36.8% (C5 quotes ~34%), local slope d ln(Y/area)/d ln S = -0.40 (C5: -0.39). OK, so neither claim is a code bug.
* 2x2 cross (`t4_cross.py`): polynomial x yield function, B=1e9, S=1e13..1e17: C5 poly: Dickman 0.757-0.767, Silverman-G 0.786-0.794; CADO c110: 0.965 / 0.969-0.970;
  CADO c135: 0.963 / 0.967-0.968. The polynomial decides, the yield function does not.
* Pre-registered question (`t4_final.py c110|c135`): CADO polys, own alpha, driver-row bounds, M2 (2 LP), S0 set by 0.608*integral(D)=row target:
  c110 S0=5.8e12: level gain over best rect 3.9% at S0/10, S0, 10 S0; area saved at equal yield 7.5% (M2), 9.1% (M0), 6.1% (M1).
  c135 S0=7.6e13: 4.0%, 4.0%, 4.0%; area saved 7.1% / 8.5% / 5.9%. dphi 0.004 vs 0.002 changes nothing (3.9%).
* MC check of the polar integrator (`t4_mc_check2.py`, 1e8 uniform samples, no polar grid): level-set area/integral and rectangle area/integral agree with polar within 0.1%; rect/level 0.9605 vs 0.9601.
* Sweep over all 61 distinct real polynomials under runs/ (c100..c135; CADO, msieve, hybrids, pools; `t4_sweep.py`, raw/sweep.tsv): rect/level mean 0.9649 se 0.0017, min 0.9135, max 0.9834
  (gain mean 3.7%, max 9.5%, none >= 10%). Per size: c100 3.2%, c110 4.1%, c120 3.7%, c135 3.6% mean gain.
* Mechanism (`t4_dial.py`): scaled coefficients |c_i| skew^i for C5's poly are 7e18 1.7e21 1.1e24 4.9e24 1.5e19 1.9e16 (four of six are 3-8 decades below c2,c3); CADO c110: 5e23 2e24 4e24 4e24 1e24 2e22.
  Lowering c4,c5 and c0,c1 of the CADO c110 poly by lambda: gain 3.9% (1), 10.0% (1e2), 14.1% (1e4), 15.2% (1e6). C5's own poly under the c100 row, M2, own alpha: rect/level 0.731 (gain 37%).
  `t4_where.py`: for C5's poly the level set loses yield at |a/b| in 1e2..1e3 (-82% of the net gain) and wins +154% at |a/b| > 1e4 (a-axis wing over 5 decades of a/b, where b is small); C5's f has a complex pair at |x| = 1.06e7 = 1.6e4 x skew.
  For CADO c110 the gain is spread over |a/b| in 1e2..1e6.
* Ellipse (`t4_ellipse.py`): global (a,b), CADO polys: best ellipse is 0.9745 (c110) / 0.9669 (c135) of the level set vs rectangle 0.9628 / 0.9613, so an ellipse captures 31% / 14% of the gain.
* Per special-q (`t4_specialq.py`, `t4_sq_analyze.py`; c110 CADO poly, row I=2^13 J=2^12, model M2, 57 distinct (q,root) lattices with q in 2.4e5..2e6, cell 8, domain +-16384; cell 4 changes nothing at 0.02%):
  model FK/level vs log2 excess of the reduced basis: [0,1) 0.954, [1,2) 0.892, [2,3) 0.773, [3,4) 0.65, [4,9) 0.45. Quoted from bench/bench.h Q_SHAPE_SKIP comment (measured): relative yields 1.09, 0.91, 0.71-0.79, 0.66, 0.51, 0.3-0.4 for the same bins.
  Normalised to the first bin the model gives 1, 0.93, 0.81, 0.68, 0.47: agrees (no tuning).
  excess <= 4 (55 lattices): best-aspect rectangle / level set 0.970 +- 0.001 (min 0.955), centred ellipse / level 0.973, free-centre rect 0.974; level-set gain over best rect 3.1% +- 0.1% (max 4.7%, none >= 10%).
  FK fixed rectangle / level 0.892 +- 0.012: the 10% shortfall of the fixed I x J is the aspect mismatch that --q-shape-skip / --q-shape-passes already handle (RUNBOOK; measured -2% time).
