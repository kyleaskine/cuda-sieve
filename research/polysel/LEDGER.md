# Idea ledger (polynomial selection effort)

One row per idea: where it came from, what was tried, result, why kept or dropped. Numbers are agents' own and unreviewed
unless marked "reviewed". Updated 2026-12-09 after the PDFs arrived.

| id | idea | source | tried so far | result / evidence | status |
|---|---|---|---|---|---|
| I1 | Drop C1 (no common root; common degree-k factor) | C1 agent | toy chain, yield model | Res bound becomes N^k; toy yield 30-90x worse | dead (3 attempts) |
| I2 | Drop C2 (two non-linear polynomials) | C2 | toy end-to-end, E-like scores | works, loses 1.4x (61 d) to 3.4x (121 d) | dead for 100-160 d |
| I3 | Reducible f | C3 | proof | never better; add a gcd check | trivial, not a track |
| I4 | Larger ring / integer multiplier c in size optimisation | C4 | lattice code, measured gap to descent | already published (BBKZ 2016, "l"), implemented in CADO; C4's gap was measured against pre-2014 descent | **merged into T3 (residual: exact vs CADO sopt)** |
| I5 | Three parameters / odd regions | C5 | continuum model | two parameters win from 48 d | dead |
| I6 | Region shape along real roots of f | C5, D4, T4 | T4 reproduced both numbers in own code; 61 real CADO/msieve/hybrid polynomials c100-c135 | C5's 34% belongs to an unbalanced random base-m polynomial; for real polynomials the best superlevel set beats the best rectangle by 3.7% (max 9.5%) per area; per special-q 3.1%; the siever already adapts the rectangle per q. Unreviewed, model-based | **killed (T4, 2026-12-09), pending reviewer spot check** |
| I7 | More than two polynomials (MNFS etc.) | C6 | toy and model | extra fields cost 10-80% each | dead |
| I8 | Asymmetric bounds as part of the evaluator | C7 | model: 14-17% of modelled cost at 150 d | sieve parameter, but the polynomial ranking depends on it | **merged into T1** |
| I9 | Optimal search fraction, adaptive stopping, sorted VOI cascade | C8, D3, D4 | models | offline curve and filters are published (Murphy 1999); the online adaptive rule is not; rho unmeasured | **T2** |
| I10 | E' (David-Zimmermann) as ranking function | D2 | replication of the paper's pair | E matches to 1%, E' ratio matches; E' has defects (printed Algorithm 1 wrong, cut-off 6c flips the ranking, chi-squared fit fails for some f) | **T1** |
| I11 | Large-prime-aware, asymmetric-bound-aware predictor validated by sample sieving on a GPU siever | P34, D2 | none | not published (medium-high confidence; search after 2020 was thin) | **T1 (the main new thing)** |
| I12 | Sample-sieve top-k as part of the driver | Boudot 2020 (about 40 candidates, top-E pair finds 10% fewer relations than chosen) | none | published practice; not in our driver | **T1** |
| I13 | Exact lattice search over (translation, rotation, multiplier, skew) in size optimisation | D1, P12 | none | BBKZ is LLL at 4 skews + heuristic translations + descent; exact global search not found in any source; Bouvier thesis p.65 says the global minimum is not guaranteed | **T3 (gate: gap to CADO sopt)** |
| I14 | Multipliers of BBKZ are 5-smooth (36, 15, 5): maybe good alpha | D1 | none | unverified | T3 side question |
| I15 | Several short lattice vectors as separate candidates for root optimisation | D1 | none | unverified | T3 side question |
| I16 | Successive halving (Karnin) over candidates | D4 | toy | bound is >=31x loose in the toy; assumptions fail for NFS (heavy tails, unequal costs, stream of arms) | use only as a tool inside T2 |

## Claims corrected this round
* "BBKZ uses LLL/BKZ" (L0, L2): BBKZ are the authors' initials; the method is LLL only (D1).
* C4's gap of 0.05-1.1 bit was measured against pre-2014 local descent, not against the current CADO size optimiser (D1).
* "rho between size score and root-optimised E is 0.7-0.8" (CONSTRAINTS_SUMMARY): three single samples; D3 finds evidence for lower (sd of log L2 after good size optimisation 0.56-0.60 against a root stage that lowers the norm by 7-11). Unmeasured.
* "+5 to 6.6% per 3x search effort" (C8, E-based) against Murphy's fitted tail (+2.1% yield per 3x, +4.7% per 10x) and Kleinjung 2006 (about +3.5% yield per 3x for d=5): units differ (E versus yield) and need one measurement (T2).
* Published search cost is 0.34% (Bai thesis, RSA-768 class) to 1.25-3% (Murphy 1999) of sieving; our driver's 12% is far above that. The C8 optimum (4-9%) came from the same model that is under test.
* C5's 34% area gain for region shape was for an unbalanced random polynomial; T4 finds 3.7% for real polynomials (D4's 3% stands).
* Murphy's printed rank correlations (0.91) do not reproduce from his own rank tables (0.87-0.88) (D2, D3).

## Results so far (c110 table, 24 own composites, 2026-12-09; agents' own numbers, not yet independently reviewed)
* **T1 evaluator (I10, I11, I12):** Murphy E already picks within 1.54% (se 0.49) of the best measured sec/urel among 20 candidates per composite; the best measured candidate is always in E's top 4. The best E' variant (B=10000) gets 0.76% (se 0.35); the paired gain 0.78 points (t=-1.5) is below the pre-registered 2-point rule. All E' variants rank better (Kendall tau 0.66 to 0.76-0.80) but the headroom is small. Verdict at c110 and default parameters: **no better than E**. Sample-sieving the top 2 removes most of the 1.5% if the sample noise is under 2%, but at c110 the sample costs more than it saves. Still open: lpb/asymmetric-lim changes, c100/c120.
* **T2a search policy (I9):** rho(size score, ln E) = 0.63 +- 0.03 (HT-weighted Spearman), 0.83 Pearson; yield vs E Spearman 0.81, slope d ln(sec/urel)/d ln E = -0.94. eps = 0.032 +- 0.004 (+3.6% E per 3x, between Murphy's +2.3% and C8's +5.8 to 7.5%). Fixed cascade saves 0 at equal E; successive halving at most 0.2% of the job; online Weitzman 1.1-1.7% (mostly from trimming the last partial stage-1 round). **Largest effect: the 12% search budget looks too large at c110: one stage-1 round and 3-6 root-optimised candidates nets +4.0 to 6.0% of the job in the model** (cost model unverified, to be calibrated and then tested end to end).
* **T4 (I6):** killed.

## Update 2026-12-09 (afternoon): T0 complete, T1 on all three sizes
* T0: 24 own composites each at c100, c110, c120; one table per size; yield measured for 20 candidates per composite (agent's measurement, not yet independently reviewed).
* T1 lead 3 (better predictor): pooled over 72 composites, no E' variant reaches the pre-registered 2-point rule. Best (P4) gains 0.72 points on sec/urel (z 1.94) and 1.11 points on unique relations (z 2.58, "inconclusive"). E' ranks better (Kendall tau +0.07 to +0.14) but moves the pick only slightly; E's regret to the best measured is 0.9-1.7%, so no large gain is possible at these sizes and settings. Status: no gain at default settings; untested at changed lpb / asymmetric lim and for short-sample noise.
* Corrections stated by the T1 agent: the earlier "P2, P3, P4 pass 1 point on unique relations" holds for c100+c110 only; the 0.3% timing noise is the c110 value (up to 1.8% at c120).
* T2b (end-to-end search-budget test, 24 fresh c110 composites, arms 6/12/20/34.2 s) started; pre-registration in research/polysel/T2b_budget/notes.md.

## Update 2026-12-09 (evening): T2b result and fresh review
* T2b (c110, 24 fresh composites design + 8 fresh composites end to end): driver with `--polyselect-budget 12` (realised polyselect wall 15 s) versus default 34.2 s. Modelled saving 4.5% of the job (95% [3.2, 5.7]); real full-driver wall 272.3 s -> 253.0 s, 7.0% (95% [4.4, 9.6]), 8 of 8 faster, 16 of 16 factorisations equal the recorded factors.
* Fresh reviewer (research/polysel/review_T2b/) recomputed every number independently and confirmed claim 1. Caveats the reviewer found, kept here: (1) the second default run found the same polynomial as the first in 12 of 12 composites, so its 0.8% sd is wall jitter only; the real per-pair sd is 3.9%; (2) the real runs cannot exclude a downstream (sieve) penalty of up to about 7 s; (3) the data support "a smaller budget in the 6-20 s range beats 34.2 s", not "12 s is the optimum" (12 s was the best of three arms); (4) the pre-registration file cannot be proven unedited from file times; no post-hoc arm choice or dropped run was found; (5) no CPU-verifier lines are in the driver logs, only the end result (factors) was checked.
* Cost model correction: root-opt wall follows about 0.72-0.79 s per candidate (the "7.4 s fixed" law was wrong); stage 1 per round about 6.0 s (2 ads per file) or 5.2 s (1 ad per file). At budgets of 12 s or less the driver killed the root-opt batch in 6 of 24 (12 s) and 12 of 24 (6 s) runs.
* Status: positive at c110 only. T2c (same design at c100 and c120) running. No gpunfs.py change yet.
