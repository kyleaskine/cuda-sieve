# C8 notes (cheap search: is 3-12% of sieve cost right?)  -- agent notes, resume from here

All scripts run as `bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 <script>'` from this directory. No GPU. Nothing committed.
Inputs read: PROBLEM.md, BRIEF.md, lit/L6, `bench/polysel/COMPARISON.md`, `bench/polysel/cells.jsonl`, `bench/polysel/data/pool.jsonl`,
`data/cado_profile.txt` (data files only, no source code).

## Files
- fit_yield.py            : within-size regression of ln(urel/q) and ln(sec/urel) on ln(E) from cells.jsonl (c110..c150, c100 excluded: msieve deg 4).
- sim_alloc.py / .out     : (a) extreme-value allocation, 5 tail families calibrated to window sd 6.7%, MC minimisation of c*n + E[S(M_n)].
- sim_amort.py / .out     : (b) m jobs share one search; C_m/C_1 and break-even m.
- sim_pipeline.py / *.out : (c) 2-stage pipeline (size score -> root-opt), policies P0 (all root-opt), P1 fixed top-k, P3 streaming index, P4 sorted + Weitzman stop;
                            single-stage fixed n vs adaptive stopping.  sim_pipeline_190.out = ratio 190 only, sim_pipeline.out = ratios 60/190/340 (P4 absent in that older file).
- calib_rho.py / .out     : which size-score/final-score correlation rho reproduces pool.jsonl deepening gains.
- sim_testsieve.py / .out, sim_testsieve_eta07.out : value of test-sieving top-j (best-arm identification).
- toy_nfs.py / toy_nfs.out: degree-2 toy NFS with zero polynomial search: factors N=8051 and N=10002200057 (= 100003*100019, our own composite).

## Measured numbers (mine, from the user's data files)
- Windows (CADO x1, disjoint ad ranges): E c100 1.423/1.249/1.365e-5; c110 5.407/6.009/5.354e-6; c120 3.524/3.609/3.140e-6; c135 1.825/1.988e-6.
  Pooled sd of ln E over windows = 0.0674 (7 dof; so +-27% relative uncertainty).
- The "3x" CADO polynomials are identical (4 digits) to a 1x window-1 polynomial at c110 (6.009e-6), c120 (3.609e-6), c135 (1.988e-6): the 3x run = best of more windows.
  3x/mean-of-1x-windows = c100 1.130, c110 1.075, c120 1.054, c135 1.043: mean +7.5% (sd 3.8%, se 1.9%).  3x/window-0 = +6.9, +11.1, +2.4, +8.9% (the quoted +9..11 is vs window 0 at c110/c135 only).
  Extreme-value prediction from the window sd alone (Gumbel scale beta = sd/1.2825): gain per 3x = 5.8%, eps = dlnE/dln(effort) = 0.052.  Measured +7.5% -> eps 0.066.  Headline 9-11% -> eps 0.078-0.095.
- Yield vs E (cross-engine, within size, n=60): d ln(urel/q)/d ln E = 0.83 +- 0.07 (resid sd 3.1%); d ln(sec/urel)/d ln E = -0.77 +- 0.07.  CADO-only (n=14): 0.85 / -0.81.
  => gamma (sieve cost elasticity to E) at a fixed q band is about 0.8; for a whole job the q range stretches when yield falls, so gamma_job >= 0.8, unmeasured (I use 0.77 / 1.0 / 1.3).
- Pool deepening (pool.jsonl): E_best k15->60 c110 +6.1%; k20->80 c120 +2.6%; k48->768 c135 0.0%.  rho (size vs final corr) that reproduces: about 0.7-0.8 (calib_rho.out).
- cado_profile.txt -> raw cands, root-opt'd cands: 1461/12, 4473/15, 5811/20, 15538/48, 42171/56 (keep fraction 0.82, 0.34, 0.34, 0.31, 0.13%).
  c2/c1 (root-opt thread-s per candidate / stage-1+sopt thread-s per candidate; assumes ropt wall x 8 threads): 58, 162, 303, 195, 341.

## Derivations
- Total cost C = t + S(E(t)), search cost t, S = S0 (E/E0)^-gamma.  dC/dt = 0  <=>  t*/S = gamma * eps(t*), eps = dlnE/dlnt.  Exact calculus, no distribution needed.
  Power-law E ~ t^eps: C(t)/C* = (b u + u^-b)/(1+b), u=t/t*, b=gamma*eps.  Sim check (sim_alloc.out): MC optimum f* vs gamma*eps within 0.003 for lognormal/exp-tail/Pareto.
- eps local = 0.80 * sd(window best): holds for every tail family (calibration), only the curvature differs.
- Throughput: power law -> f* independent of throughput ratio k; n* ~ k^(1/(1+b)); total cost ~ k^(-b/(1+b)).  Gumbel-type tails: f* falls slowly with k
  (gamma=1: 5.4% at k=1 -> 5.1/4.8/4.6/4.4% at k=3/10/30/100); bounded (Weibull-domain) tails: f* falls fast (k=30: 1.4-2.1%).
- Amortisation over m jobs: per-job optimum t*/m = b S  => per-job search share stays b; search/one-job-sieve = m b; C_m/C_1 = m^(-b/(1+b)) (sim agrees: 0.894 at m=10, 0.808 at m=100 for exp-tail).
  Break-even for a shared polynomial that is worse by delta in E: m* = (1-delta)^(-(1+b)/eps)  (sim: delta 5%/10%/20% -> m*=3/8/104 exp-tail, 3/8/78 Pareto).
- Weitzman/Pandora, one box type with recall: reservation value x* solves E[(X-x*)^+]=c; stop when best >= x*.  In our units the saving function is S(M)-S(max(M,z)); linearisation error ~0.2% (spread of M is a few percent).

## Dead ends / caveats
- First streaming policy (root-opt decided at arrival, one-step lookahead stopping, "P3") was WORSE than a fixed top-k cut (up to +3.5% cost): it cannot use hindsight rank.  Fixed by P4 (store candidates, root-opt in descending size score, Weitzman stop).
- bounded-tail rows with k<1 in sim_alloc.out hit the lower edge of the n grid (n*/nw=0.0333 or M<=0 mask): ignore; k>=1 rows are valid.  Lognormal/exp-tail k=0.01 rows are also at the grid edge.
- sim_alloc baseline c is set so that today's effort is optimal (n*=n_w), so "baseline f*" is gamma*eps by construction; the claim tested is the *shape* in k.
- n_w=1e4 effective independent candidates per window is an assumption (the raw counts per window in cado_profile.txt are 1.5e3..4e4).
- Window iid assumption (disjoint ad ranges) and "E is the objective" are assumptions; sieve yield noise vs E is only measured cross-engine.
- I did not verify literature (Weitzman, Gittins, secretary 1/e, Hyperband) beyond L6 snippets; classical statements marked as such in the report.
