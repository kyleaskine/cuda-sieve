# C7 notes (two-sided smoothness). Agent: Sonnet 5.5. Started 2026-12-08.

Rules: CPU cmds via `bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 <cmd>'`, max 2 heavy procs, no GPU, write only here.
Tools: python3 (numpy 1.26, scipy 1.11, sympy 1.13), gp 2.17.1, gcc 13. advisor tool was unavailable.

## Sources read
- eprint 2023/801 (Bouillaguet-Fleury-Fouque-Kirchner, "We Are on the Same Side"): ABSTRACT only (via fetch). Slides
  (iacr.org .../173/slides.pdf) read in full by pdftotext. "Same side" = a SIEVING STRATEGY (batch factoring + ECM after
  sieving only medium primes); relations are still smooth on BOTH sides. It is NOT a relaxation of C7. Slides report
  (quoted from slides, example A/B from RSA-250 data, not used by us): 0.89-0.90 relations ratio, 0.81-0.82 time ratio,
  local speed-up 1.10. We do not use any third-party number as input; only quote those slide numbers as such.
- lit/L4: Lenstra et al. 2003 "did not test" independence (quoted via L4 report, secondary).

## Plan (three lines)
 (a) what LA needs; weakenings: A1 force G side square by construction (QS-style a=b*m-c^2), A2 large primes/partial rels
     (re-rank under semi-smooth model), A3 asymmetric bounds, one-sided + batch.
 (b) asymmetric bounds model, Dickman at 150 digits: model.py
 (c) independence measurement on 60-80 digit instances: C sieve + gp roots.
 Toy chain check (d=2 NFS on ~20-digit N) for relaxations.

## Log
- dick.py: Dickman rho (Chebyshev piecewise exact to u=10, saddle point /(1+0.0695/u) beyond; checked rho(2..10),
  rho(20)=2.46e-29 against known values) + semismooth(u,k,nlp) heuristic (1/v Buchstab integrals).
- lat.gp (gp): LLL on the lattice {c : sum c_i b0^i b1^(d-i) = 0 mod N}, N=80 digits, d=4: for g=(b1,b0) both ~N^theta,
  shortest vector has ln|c|/lnN = theta for theta<0.2 (these are multiples x^j*g, REDUCIBLE) and 0.193..0.200 for
  theta>=0.2. So the resultant bound alone is too weak: irreducible f needs ln|f| >= max(lnN/(d+1), lnN - d ln|g|).
  (with b0 random mod N: 0.19..0.20 for all theta; |g|~N then.)  First model run without this max() gave a spurious
  2000x gain from "theta free"; corrected in model_b.py.
- model_b.py (150 digits, d=5; alpha_F=-5, alpha_G=0 assumed; cost = sieve area + kappa*Pi^2, kappa calibrated so matrix/sieve=beta
  at sym optimum; NO large primes in this run): asym bounds optimum B_F~10^10.1, B_G~10^9.7 (beta=.1), cost ratio sym/asym
  = 1.144 (beta .03), 1.149 (.1), 1.156 (.3). theta stays at base-m 1/(d+1)=0.1667 (trading ||g|| for ||f|| never pays).
- sieve.c: exact census; validated against gp factor() on A=60 (identical counts 4407 48 196 2 360 943 75).
  inst60.txt: D=60 d=3 B=2e6 seed7 (N=616242455262301199596156033819644954386855109740644176301303 = 739394080561200032391000647567 * 833442505780643034572338499609, our own random primes).
  inst80.txt: D=80 d=4 B=5e6 seed 11 (p,q in inst80.txt line 1).
  r60.txt (A=16000), r80.txt (A=12000), strata = 1/4 u bins of (lnF/lnB, lnG/lnB):
  60-digit: both=33965 vs stratified expectation 35526.6 -> ratio 0.9560 +-0.0052 (z=-8.5); 1LP version ratio 0.9793 +-0.0007
  80-digit: both=7774 vs 8092.7 -> 0.9606 +-0.0108 (z=-3.6); 1LP 0.9829 +-0.0014.
  Unstratified ratio 0.978/0.988 (size correlation hides part of it).
  analyze.py computes these.
- sieve.c extended: P0 arg -> strata by size of rough part (primes<=P0 removed). Run: `./sieve inst60.txt 16000 1.5 1 1 100 > r60b.txt`
  (A=16000, L=B^1.5, P0=100), also inst80.txt A=12000, inst60_21.txt / inst60_22.txt A=12000 (seeds 21, 22). analyze2.py prints.
  RESULTS (joint smooth count / stratified-independence expectation, +-1sd):
    inst60 (alpha_F=0.32): size strata 0.9543+-0.0052 (z -8.8); rough strata (P0=100) 0.9923+-0.0052 (z -1.5); 1LP 0.9785+-0.0007
    inst60_21 (alpha_F=1.37): 0.9663+-0.0064 ; rough 0.9919+-0.0064 ; 1LP 0.9842
    inst60_22 (alpha_F=1.51): 0.9808+-0.0072 ; rough 1.0029+-0.0072 ; 1LP 0.9850
    inst80 (alpha_F=0.31): 0.9583+-0.0108 ; rough 0.9862+-0.0109 ; 1LP 0.9817
  => small NEGATIVE dependence of 2-5% in the joint rate; vanishes after conditioning on the small-prime-free sizes ->
     mechanism: p|F and p|G are mutually exclusive for the same p unless p|Res (roots a/b=r_f vs m differ).
     alpha_F from alpha.gp (primes<=2000 only). 4 points, ratio rises with alpha_F (monotone but only 4 pts).
- toy_nfs.py (d=2 NFS, f=x^2-D, g=x-m, N=13 digits, own random primes): sym, asym (B_F=3000,B_G=600), lp (B_F=3000,
  B_G=300 + one G large prime <=B_G^2, singleton removal) all end in the correct factors (run lines in report).
- a1_square.py: G forced to -k c^2: best T_needed = 1.2e24 candidates (B=1e14) at 150 digits d=5 vs model_b sieve ~1.8e15 points.
- oneside.py (F smooth only, G arbitrary, singleton pruning): toy A=1500 B_F=3000: 51038 F-smooth pairs; with free primes
  <=100: 18411 survive vs ~5184 columns (works only because G<=4e9 in the toy); scaling argument says hopeless at 150 digits.
- run_b_lp.py (2LP, k=1.5 both sides, optimistic: every partial counted as full): asym/sym cost ratio 1.157 (need_mult 1),
  1.167 (need_mult 2); LP vs no-LP model cost ratio ~1.6e4 (optimistic upper bound, not measured).
- rank_lp.py: Spearman between B-smooth ranking and asym / 1LP / 2LP rankings 0.988-0.9996 on a synthetic pool (assumed spreads).
- foc.py: FOC check B_F/B_G = (w_F-phi_F)/(w_G-phi_G): 2.33 predicted vs 2.35 optimum; dlnY/dalpha_F ~0.177 per unit at u=4.3, lnB=14.5.
