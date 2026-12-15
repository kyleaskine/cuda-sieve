# T2 search policy, part a (measurement and simulation from T0's c110 table). Notes, timestamps local 2026-12-09.

All scripts: `nice -n 19 bash -c 'ulimit -v 8388608; python3 -I <script>'`, one process, CPU only, no GPU, nothing written outside this directory
and the scratchpad. Inputs read: AGENT_RULES_POLYSEL.md, PLAN.md, D3, D4, constraints/C8/notes.md, T0_data/notes.md, T0_data/raw/c110.jsonl,
c110_composites.json, raw/T0c110_*/pool.jsonl (size score of every pool candidate), `gpunfs.py` (SIEVE_US_PER_REL, rels_wanted via select_row, read by import).

## Pre-registration (written before any correlation, rank, subsample or policy number was computed)
What I had seen before writing this (descriptive, from T0's notes and file headers, not analysis): c110 stage walls (stage 1 + size opt 24.7 s, driver root-opt 9.1 s,
table root-opt 57.9 s for 80 candidates, one yield run 23.5 s), pool size about 3630, the table layout, that the 1x pool has 30 leading coefficients (ad),
and a few raw lines of the yield log. I have not looked at any E value against a size score.

### Conventions
* Size score s = `size_exp_E` (CADO's printed exp_E after size optimisation, natural-log units, LOWER is better). I use S = -s so that larger is better for every sign.
* Final score: primary Y = ln(E) with E = `E` (common evaluator, driver's area/Bf/Bg). Secondary Y' = -`ropt_exp_E` (CADO's printed log-scale score after root optimisation, same scale as s).
* Pool = every distinct size-optimised candidate of a composite (`raw/<id>/pool.jsonl`, N about 3600, S known for ALL of them). Table = the 80 root-optimised candidates per composite
  (`sample_kind` top = size rank 1..60, random = 20 drawn uniformly from ranks 61..N). Yield = 20 per composite (15 best E of the 80, 5 random from the other 65).
* 24 composites are the unit of replication. Every mean has a standard error over composites (sd/sqrt(24)); I also count the composites where the quantity goes the wrong way.
* Cost units (seconds, measured by T0 at c110, per composite where recorded): c1 = wall_stage1_sopt / pool_size per candidate (stage 1 + size optimisation, 2 polyselect threads);
  c2 = wall_ropt_table / 80 per root optimisation (-t 8, P-cores); c3 = mean wall_bench of a yield run (100000 q band, GPU) for one full-band yield sample.
  Whole job (gpunfs, c110): expected_total_seconds(110) = 284.8 s = (sieve 109.2 + filter 113.4 + LA 10 + sqrt 18)/(1-0.12); search budget 34.2 s; 1 percent of the job = 2.85 s.
  Sieve cost S0 = SIEVE_US_PER_REL[110] x 1e-6 x (rels_wanted target 10.0M x 1.05) = 109.2 s. Filter, LA and sqrt are taken as independent of the polynomial.
  Elasticity gamma = d ln(sec per unique relation)/d ln E, measured here by within-composite regression on the 480 yields; a better E lowers sieve time as S0 (E/E0)^-gamma.

### Question 1: rho and rank retention (what is estimable)
Design facts: the top 60 are a census of ranks 1-60 (exact for that stratum); ranks 61..N are a simple random sample of 20 per composite (weight (N-60)/20 about 177 each).
* 1a, per composite and pooled by mean +- se over 24: Spearman and Pearson of (S, Y) in (i) the top-60 stratum (range restricted, exact), (ii) the random-20 stratum (unbiased for the rest of the pool,
  small n), (iii) all 80 with Horvitz-Thompson weights (1 for top, (N-60)/20 for random; weighted Pearson and weighted Spearman with the pool-wide size rank as the x variable).
  Same three for Y'. The headline rho is (iii) with (i) and (ii) beside it. I also report Pearson on the raw 80 unweighted only as a label of what NOT to use.
* 1b, P[E-best in the best x% by size]: x = 5, 10, 20, 50 percent. Two versions, kept separate:
  (A) design-exact, within the top-60 stratum: P[the E-best of the top 60 has size rank <= x% of 60 (3, 6, 12, 30)], plus top-3 version (mean fraction of the 3 E-best that fall in the best x%, and P[at least one does]).
  (B) whole-pool, MODEL-BASED completion: impute Y for every pool candidate not in the table (conditional law from the fit below), then compute P[pool E-best (or top-3) is in the best x% of the pool by size].
  The completion model: Y = a_c + b*S + e, composite offset a_c, e drawn from the pooled empirical residuals of the table, with the slope b and residual law estimated by pooled least squares and
  ALLOWED to depend on S through a local (binned) residual-sd check. Validation before use: fit on the random-20 stratum only (480 points) and predict the observed top-60 stratum (mean Y, best Y of the 60 per composite);
  if the predicted best-of-60 differs from observed by more than 1 se in mean over composites, the completion is declared unreliable and (B) is reported as such.
  Intervals: bootstrap over composites, 2000 resamples (percentile, 95 percent).
* 1c: rho2 = same statistics for yield: Z = -ln(sec_per_urel) against Y (and against S). Selection of the 20 depends on E (top 15 by E), so correlation is biased down by range restriction; I therefore also report the regression slope of
  ln(sec/urel) on ln E with composite fixed effects (selection on the regressor does not bias a slope), its residual sd, gamma, the HT-weighted correlation (weights 1 and 65/5), and P[yield-best of the 20 is E-best of the 20] and the mean regret in sec/urel of the E-best versus the best of the 20.

### Question 2: effort-to-E curve
Effort proxy: number of leading coefficients (ad values) processed (cost c1 is per candidate and the window is 30 ads); also candidate-level random subsampling as a second proxy.
For a random fraction f of the ads (resp. candidates) taken without replacement (200 draws per composite per f in {0.1,0.2,0.3,0.5,0.7,1.0}), the policy outcome is the best Y among the top-12 by size score of the subsample (the driver's policy, k=12);
exact (observed Y) whenever all 12 are in the table, imputed otherwise with the share imputed reported. Then:
* Fit Ybest(f) = a + eps*ln f over the f where the imputed share is under 10 percent (primary) and over all f (secondary). eps = d ln E/d ln effort; per 3x: 3^eps - 1. Compare with (i) C8 +5.8 to 7.5 percent per 3x (eps 0.052-0.066), (ii) the digest's Murphy-based +2.1 percent YIELD per 3x
  (ln-yield elasticity 0.019; in ln E units with gamma measured here this is about 0.019/gamma), (iii) a Murphy-type tail check: exponential-tail rate b_s fitted by maximum likelihood to the excesses of the size score over the 10th percentile of the whole pool, compared with 5.92 (units caveat: Murphy's E~ and CADO's exp_E are both
  natural-log scores but not the same function; the comparison is of order of magnitude only), and the predicted gain per 3x = (slope of Y on S) x ln3 / b_s.
* Extrapolation beyond 1x is NOT possible from this pool: the 30 ads are one window, and the dependence of the pool on the ad range is not observed beyond ad 1800. I will say so and give the dependence on ad within the window (size score and Y by ad).
* Replicate-window experiment (design only): cost computed from T0's recorded walls; windows of 30 ads at 1x, nested cumulative best at 3x, 10x, 30x, same composite, disjoint ad ranges; sample size from the observed between-window sd.

### Question 3: policy simulation
Joint law = the table as observed (S, Y exact for table members) plus the completion above for non-members (flagged). Per composite 200 random draws per configuration (subset of ads, fraction f). Bootstrap over composites (2000) for intervals.
Policies:
(a) all: root-optimise every candidate of the full pool (E-best of the completed pool; mostly imputed, reference only).
(b) fixed cascade: fraction f of the pool, root-optimise the best k by size (k = 1,2,3,4,6,8,12,16,24,32,48,60, and 100/200/400 flagged as imputed), pick the best Y. k=12, f=1 is the driver (baseline B0).
(c) online Weitzman/Pandora: candidates opened in descending size score; leave-one-composite-out fit of Y | S ~ N(a_c + b S, sigma^2), a_c for the new composite taken as the prior mean (c1) or updated online by the mean residual of the candidates opened so far (c2).
    Value of one unit of ln E = lambda = gamma x S0 seconds (so the rule is in seconds). Reservation value z_i of candidate i solves E[(Y_i - z_i)^+] = c2/lambda; stop when the best Y so far >= z of the next candidate in size order (z is monotone in S).
    Sweep lambda' = m x lambda with m in {0.1..10} to trace the frontier.
(d) successive halving of the last stage: arms = the k0 best by Y among the ropted set (k0 = 2,3,4,6,8,12,15); every arm gets a sample of fraction phi of the 100000 q band (cost phi x c3, linear, no fixed part); halve to the best half by sample sec/urel, keep doubling the sample for survivors
    (Karnin's schedule with total budget T); pick the last. The truth of an arm is its measured full-band ln(sec/urel) when it is one of the 20 measured, otherwise gamma-regression plus a residual drawn from the empirical residuals (flagged, share reported).
    Sample noise is NOT measured anywhere in T0 (only full-band yields exist): modelled as sd of ln(sec/urel) = sigma_q / sqrt(n_q phi) with n_q = 7751 special-q per band and sigma_q in {0.2, 0.4, 0.8} (per-q relative sd of relation count), reported as a sensitivity, not as a measurement. Two accountings: full cost, and cost of losing arms only (the winner's relations are reusable).
Outputs per policy: expected best ln E (and measured/ modelled yield) at equal total cost (cost grid: 5,10,15,20,25,34,50 s), and cost to reach the baseline B0's mean E (interpolated on the frontier), with bootstrap intervals; and the saving as a percent of the 284.8 s job.

### Question 4: decision rule (from the brief, fixed)
'integrate' if some policy saves at least 2 percent of the whole c110 job (5.7 s) at equal expected E with the bootstrap interval excluding 1 percent (lower 95 percent limit above 2.85 s);
'kill' if all policies are below 1 percent. Anything else is 'undecided'.
Selection control: the configuration of each policy (f, k, lambda, k0, phi) is picked by the criterion on the other 23 composites (leave-one-composite-out) and evaluated on the held-out composite; the headline saving is the mean of those held-out values.
Because that picks a configuration whose E is only approximately equal to the baseline's, the held-out saving is "net job seconds saved" = cost saved + (change in sieve seconds implied by the change in mean ln E through gamma and S0), reported together with the raw E difference.
SECONDARY, not part of the pre-registered rule and labelled so: the same net-job-seconds at the best search effort when f<1 is allowed (this is the question "is the 12 percent budget too large"); if it passes the 2 percent bar I report it as a flag for the replicate-window experiment, not as 'integrate'.
Known weaknesses stated in advance: one pool realisation per composite (CADO is not bit-reproducible); the ad window is one 1x window; imputed non-table E; sample-noise model for (d); yield measured on one band, not the whole job; wall seconds of CPU and GPU added as if sequential.

## Log of runs (all `nice -n 19 bash -c 'ulimit -v 8388608; python3 -I scripts/<x>.py'`, single process, no GPU; outputs in raw/)
* q1_rho.py -> raw/q1.txt ; q1b_completion.py -> raw/q1b.txt (first completion model, linear; rejected, see below) ; q1c_loco.py (model.py: composite offset + piecewise-linear g(S) + S-dependent sd + empirical standardised residuals) -> raw/q1c.txt
* q2_effort.py -> raw/q2.txt ; cost_fit.py -> raw/cost_fit.txt ; q1d_q2d.py -> raw/q1d_q2d.txt
* q3_sim.py 200 [quant|lin] [R1|R2] -> raw/q3_sim*.npz ; q3_agg.py [gamma|-] [tag] -> raw/q3_agg*.txt (tags: '' quant+R1, _lin = lin+R1, _R2, _lin_R2; q3_agg_g0.8/g1.1 = quant+R1 at other gamma)

## Deviations from the pre-registration (made after seeing data; stated so they can be judged)
1. The linear-in-S completion model (pre-registered form) failed its own validation: fitted on the random 480 it predicts the top-60 mean Y 16 percent too low and the best-of-60 32 percent too low (raw/q1b.txt; slope of Y on S is 0.21 in the random stratum and 0.12 in the top 60, and residual sd rises from 0.08 to 0.2 toward bad S). I replaced it by model.py (piecewise-linear g, S-dependent sd) and validated it leave-one-composite-out (raw/q1c.txt: mean Y of the held-out top 60 +0.0007+-0.0010, max-of-60 +0.0076+-0.0065, held-out random draws above the q-th best of the top 60: 0/0.1, 0/0.5, 0/1.2, 1/2.9, 6/13.3 observed/expected for q=1,3,6,12,30; the model overstates the upper tail of the rest of the pool by about a factor 2, which is conservative against the cascade).
2. Cost model. The pre-registered units (c1 = wall/pool size per candidate, c2 = table wall/80 per root optimisation) are the primary ones ('lin' stage-1 cost with a fixed start c_start = 2.9 s fitted as wall minus ceil(F/4) work-unit walls, 'R1' ropt linear 0.724 s). After reading T0's logs I found that (i) stage 1 runs 4 CADO clients in parallel over about 15 work-unit files of 5.45 s each, so wall comes in rounds of 4 files ('quant', not pre-registered); (ii) root-opt wall is NOT linear in the number of candidates: T0's 8-polynomial batch took 12.8 s and the 24-polynomial batches 15.0 s (raw/q1d_q2d.txt; the 8-batch holds only random candidates, so this is suggestive, not a clean fit). R2 = fixed 7.4 s + 0.139 s per candidate, anchored to the driver's measured 9.1 s for k=12. All four combinations are reported; the pre-registered primary is lin+R1.
3. Equal E is only approximately met by any configuration, so the headline is the leave-one-composite-out held-out saving with its (small) held-out dlnE shown, as pre-registered.
4. Policy (d) uses the driver's 12 root-optimised candidates as arms (k0 = 2..12 best by E), not a 80-candidate table, so that no extra root optimisation is charged; truth = measured full-band ln(sec/urel) (share measured given in the output), otherwise gamma-regression plus a drawn residual.
5. Murphy comparison: unit conversion done with gamma = 0.94 measured here.

## Results (see the final report text for the tables; numbers here are copied from raw/*.txt)
Q1: HT-weighted pool-wide Spearman(S, ln E) 0.627 +- 0.026, Pearson 0.827 +- 0.025 (24 composites; none negative; 1 below 0.3); top-60 census 0.398 +- 0.025 / 0.440 +- 0.020; random-20 0.611 +- 0.028 / 0.821 +- 0.028. With CADO's printed ropt_exp_E as Y': HT Spearman 0.756 +- 0.018, Pearson 0.870 +- 0.015.
  Within the top-60 the E-best has size rank median 5.5, mean 8.9; P[E-best in the best 3/6/12/30 of 60] = 0.42/0.58/0.79/0.92. Among the driver's best 12: E-best is the size-rank-1 candidate in 9 of 24.
  Whole pool, model based: P[pool E-best in the best 1/2/5/10/20/50 percent] = 0.76/0.83/0.91/0.97/0.99/1.00 (bootstrap CIs in raw/q1c.txt); P[E-best has size rank > 60] = 0.19 +- 0.06 (model; observed 0 of 480 random draws beat the top-60 best).
  rho2: Spearman(lnE, yield) 0.807 +- 0.018, Pearson 0.914 +- 0.014; slope d ln(sec/urel)/d ln E = -0.940 +- 0.017 (gamma), within the top 15 only -0.954 +- 0.048; residual sd 4.3 percent; the yield-best of the 15 best-E is within the best 3 by E in 92 percent; E-best is yield-best in 54 percent; regret 1.54 +- 0.49 percent mean, 8.9 percent max; 0 of 120 random-5 beat the top-15 best yield.
Q2: eps = d ln E/d ln effort = 0.032 +- 0.004 (files) / 0.031 +- 0.005 (candidates), f in 0.3..1, i.e. +3.6 / +3.4 percent per 3x; two-point 0.7->1: 0.026 +- 0.007 (+2.9 percent per 3x, falling toward f=1). Tail of the size score: exponential rate b_s = 3.08 / 2.90 / 2.66 / 2.52 / 2.26 over the best 1/2/5/10/20 percent (not constant, so not exactly exponential), versus Murphy's 5.92. Exponential-tail prediction 4.7-5.4 percent per 3x. Murphy converted: +2.1 percent yield per 3x = about +2.3 percent E. C8: 5.8 (EV prediction) to 7.5 (measured, 4 composites at c100-c135, se 1.9).
Q3: see final report.
