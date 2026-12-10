# msieve vs CADO-NFS polynomial selection (own numbers, RTX 3070 + i5-12600KF, -t 8)

Raw logs: `third_party/work/polysel/` (git-ignored). Committed: scripts here, `cells.jsonl` (one line per
engine/cell), `summary.tsv`, `data/*` (small tables). Run 2026-12-06/07.

## Method
- **Numbers:** c100, c120, c135, c150 from `bench/nfsdriver_tests/numbers.tsv`; c110 is `oracle/c110.job`'s N
  (the RUNBOOK tradeoff tables use it). Budget = the driver's 12% rule (`polyselect_budget`: 15 s, 34 s, 83 s,
  500 s, 3256 s) and 3x that. Windows = disjoint leading-coefficient ranges (3 at c100-c120, 2 at c135, 1 at c150).
- **Engines** (`ms_engine.py`, `cado_run.py`, `run_matrix.py`), all enforced by an external wall clock:
  `cado` = gpunfs.py stage (b) unchanged (measured before the root-opt budget change below); `ms-cpu` = 8 x `msieve -np`, disjoint
  coefficient blocks, SIGINT at the budget; `ms-gpu` = msieve-cuda `-np1` until 45% of the budget, 8 x `-nps`
  until 85%, 8 x `-npr` best-first (default thresholds; a first split of 55/80% cut `-nps` short, kept as
  `*-s55` in `cells.jsonl`); `hyb-a` = ms-gpu candidates -> CADO `polyselect_ropt`; `hyb-b` = CADO's own pool
  -> `msieve -npr` (min_evalue off, same nrkeep).
- **Evaluator:** CADO `skewness` then `score` at the area/Bf/Bg `gpunfs._root_opt` uses (reproduces 5.407e-06 for
  oracle/c110). msieve's own score is incomparable (E ~1e-9 vs 1e-6) and only used to pick its best polynomial.
- **Sieve yield:** `bench --pipeline --cofactor` on the driver's parameter row, fixed q band from the row's qmin
  (width 180k/100k/100k/160k/300k at c100..c150), unique (a,b); runs are deterministic (two runs: same counts, 0.3%
  time). `sec/urel` = bench wall per unique relation (startup included, equal across polynomials of a size).
- **Sources:** msieve CPU = third_party/msieve (gchilders/msieve_nfsathome master 059b79e), GPU =
  third_party/msieve-cuda (branch msieve-lacuda-nfsathome 0f25603). `git ls-remote` on 2026-12-07 shows both are
  the upstream heads, nothing newer to fetch. GPU stage 1 works on sm_86 (log: "selected card has CUDA arch 8.6").

## 1. Does msieve respect its time budget? (claim 1: true, in four ways)
`poly_deadline=X` is **CPU seconds, summed over threads** (`getrusage(RUSAGE_SELF)`, poly_skew.c "time limit set to
%.2f CPU-hours"; GPU adds `gpu_elapsed` per thread). It is tested **only between leading coefficients** in
`stage1.c:search_coeffs` (the per-coefficient limit is hard-coded 8640000 s) and, on GPU, against the total of
*finished* tasks while the pool queues >=10 coefficients and `gpu_data_free` drains them. Wall seconds, requested
= the 12% budget as CPU-s (`data/stage1_deadline.tsv`, `native_np.tsv`):

| size, requested | `-np1` CPU 1 thr | `-np1` GPU -t1 | `-np1` GPU -t8 | `-np` CPU | `-np` GPU -t1 / -t8 |
|---|---|---|---|---|---|
| c100, 15 | 17.8 | 30.4 | 4.8 | | |
| c110, 34 | 35.6 | 63.3* | 4.1* | 47.1 | 63.7* / 7.2* |
| c120, 83 | 115.9 (+40%) | 242.6 (2.9x) | 32.9 (0.4x) | 134.3, **0 polynomials** | 230.1 / 122.4 |
| c135, 500 | 531.8 | 898.3 (1.8x) | 87.5 (0.17x) | | 568.2 / 291.1 |

(*) default norm gives the GPU path no hits at c110 (see 3); `stage1_norm=5e16` used. Mechanism: wall != requested
in both directions (-t sets how many threads add CPU time; up to 4 GPU worker threads); the overshoot at c120/c135 is
one coefficient (29 s / 265 s of CPU stage 1) plus the queue drain (about 12-16 coefficient-times at -t1).
**Stages:** standalone `-nps`/`-npr` ignore `poly_deadline` (c135 `-npr`, deadline 5 s: 103 s, whole file); the only
control is the wall-clock `-d <minutes>` (SIGINT): 60.0 s on CPU stage 1, 60.2 s on GPU stage 1, 60.0 s on `-npr`,
but whole minutes only. External SIGINT works the same (the harness's msieve engine overran its budget by 0.05-0.2 s in every cell).
Other paths: with a poly already in `<nf>.fb` msieve skips selection silently; `.m/.ms/.p` append across runs.
**Cost per stage** (1 thread, `data/followups.txt`): `-nps` 0.11-0.25 ms/hit, keeping 0.02-1% of hits;
`-npr` 0.03 s (c100) to 1.4 s (c135) per candidate. **Failure mode:** with default `min_evalue` msieve returns nothing
when no candidate beats it: `-np` CPU c120 (134 s), `-npr` c120 on 7 candidates, ms-gpu c120 in 2 of 3 windows
(w2: the default norm leaves no hits above ad ~460), tuned c120 `stage1_norm`x0.5.
The same defect exists in our driver (before the root-opt budget change): CADO stage 1 finished on time but root-opt ran 46 s against a
20 s estimate (c120 +31%/+23%/+4%). Fixed, see section 5.

## 2. Quality at equal wall budget (claim 2: mostly true, with variance)
Mean over windows, ratio to CADO's polynomial of the same window (`data/aggregate.txt`). E = common-evaluator Murphy
E; `s/u` = sieve seconds per unique relation (>1 = worse than CADO). CADO E (window 0, 1x): c100 1.423e-05, c110
5.407e-06, c120 3.524e-06, c135 1.825e-06, c150 6.368e-07; its window spread is +-4..7% (c110 5.35-6.01e-06).

| size x1 | ms-cpu E / s/u | ms-gpu E / s/u | hyb-a E / s/u | hyb-b E / s/u |
|---|---|---|---|---|
| c100 (msieve degree 4) | 1.13 / 1.02 | 1.11 / 1.08 | 1.02 / 1.12 | 0.97 / 1.09 |
| c110 | 0.96 / 1.07 | 0.99 / 1.01 (1 win) | 0.87 / 1.14 (1 win) | 0.98 / 1.01 |
| c120 | 0.92 / 1.11 | 0.93 / 1.06 (1 of 3 gave a poly) | 0.88 / 1.15 | 0.96 / 1.09 |
| c135 | 0.90 / 1.08 | 0.97 / **0.95** | 0.90 / 1.04 | 0.98 / 1.03 |
| c150 (1 window) | 0.94 / 1.12 | 0.92 / 1.16 | 0.91 / 1.17 | 1.00 / 1.06 |
| 3x: c110, c120, c135 | .89 .87 .91 / 1.02 1.13 1.03 | .89 .91 .97 / 1.08 1.09 .98 | .89 .89 .87 / 1.08 1.17 1.09 | 1.00 .97 1.00 / 1.01 1.12 1.02 |

- **c100:** msieve's default is degree 4 and its E is *higher* (CADO deg 5), but its polynomials sieve 2-24% worse
  per relation (urel/q 0.78-0.97): E at CADO's area misranks degree 4 vs 5 for this siever. msieve degree 5 is
  unusable here (no norm table below 100.0 digits; CPU finds nothing in 15 s, GPU no hits).
- **Where msieve is level:** only c135 GPU (E 1.93e-06 vs 1.83e-06 in w0, 1.75e-06 vs 1.99e-06 in w1, 3x: 0.97) in
  0.88 of the budget. That is inside CADO's own +-9% window spread: a tie, not a win. (c100: see the first bullet.)
- hyb-b equals CADO's E from c110 up but sieves 1-6% worse; hyb-a (CADO ropt on msieve's pool) is the worst
  combination: `polyselect_ropt` sees nrkeep entries while `-npr` works through hundreds (c150: 860 entries in 210 s). Yield tracks E except for degree 4 and hyb-b.
- 1x -> 3x helps CADO most at c135 (+9%, the known 1.988e-06 polynomial) and c110 (+11%); msieve GPU stops
  early at c110-c120 (default coefficient range exhausted after 15-80 s), CPU gains nothing.
- msieve variance: CPU windows are tighter than CADO's (c120 3.10-3.16e-06) but lower.

## 3. Hybrids, throughput, and what is worth porting
**Root-opt on one pool** (`data/pool.jsonl`, CADO's size-optimised candidates, msieve -npr 8 procs vs `polyselect_ropt`
-t 8): c110 15 cands 9.1 s vs 10.5 s, E 0.96x; c120 20 cands 9.6 s vs 46 s, 0.94x; c135 48 cands 25 s vs 166 s,
0.97x; c150 56 cands 33 s vs 807 s, 1.00x. A 4x deeper pool for msieve: c110 +6%, c120 +2.6%, c135 +0%.
msieve root-opt is 5-24x faster at equal E, but its polynomials yield 2-6% less. Reinvesting the saved
15-25% of the budget in stage 1 buys about +2% E (3x effort = +9%): net ~0, so not adopted.
**GPU vs CPU stage 1 at equal `stage1_norm`** (`data/stage1_equal.tsv`, nps survivors = hits passing size-opt):
c120 ad 24-120: CPU 655 s -> 90 survivors (best norm 3.6e14), GPU 20.3 s -> 7 (4.7e14): 32x faster per thread,
12.9x fewer survivors = 2.5 CPU threads (0.3x of 8). c135 ad 120: 530 s -> 24 vs 14.9 s -> 1. Over a wide c135 range
the GPU gave 208 survivors in 225 s (4.99M hits) but needs 218 s of 8-thread `-nps`: 0.47/s against 0.36/s for
8 CPU threads, i.e. ~1.3x. The default norms were tuned for CPU: at c110 they leave the GPU with **zero hits**
(p range 211-508 gives no progressions; 5e16 needed), tightening to x0.25-0.5 raises survivors/s 3-6x on single
coefficients (`stage1_gpu_sweep.tsv`) but not the final polynomial (c120 3.22e-06, c135 1.77-1.82e-06, vs 3.17/1.93).
**Where CADO's time goes** (`data/cado_profile.txt`): stage-1 work units spend 59/61/40/46/31% of their thread
time in size-opt (c100/110/120/135/150); wall = size-opt phase + root-opt (15/31/43/32/25% of the stage: 2 s of 13,
10.5 s of 34, 46 s of 108, 166 s of 526, 807 s of 3252). **Port estimate (Amdahl):** a perfect port of sopt
removes <=25-50% of the stage, of ropt <=15-43%, of both at most the 12% budget itself; the return on search effort
is +9-11% E per 3x, i.e. ~4% of sieve time. A realistic 3-5x port therefore saves 2-4% of a job, at c135 about 70 s.
The kernels are double-precision (the 3070's fp64 is 1/64 of fp32 by spec; not measured here), small per-candidate
problems, and msieve's CUDA stage 1, the part that does fit a GPU, delivered ~1.5-2.5 CPU threads here.
**Verdict: not worthwhile; msieve's own cheaper root-opt shows the cheap win is algorithmic, and it does not pay.**
*Update 2026-12-08 (`gpu_ropt/README.md`):* an existing CUDA port of CADO's root sieve + tuning MurphyE
(gnfs-gpu-lab `gpu-ropt`) spliced onto our CADO gives 3.6x (c110) to 1.8x (c150) on root-opt against pinned
stock, with the same best polynomial (0 MurphyE mismatches in 260k checks): ≈ 1-2% of a job, optional and low
priority. Unpinned stock root-opt is bimodal (up to 2x slower, the driver's runs included); pinning it to the
P-cores is worth about as much as the port.

## 4. Verdict and recommendation
1. *"msieve does not respect its budget":* confirmed and quantified (section 1): CPU-seconds units, coefficient
   granularity, GPU queue drain, no limit at all on nps/npr, silent empty result. `-d`/SIGINT is the only hard
   limit. 2. *"msieve is not as good":* at c110-c150 CADO's polynomial is 3-13% better in E and 5-16% cheaper to
   sieve in 4 of 5 sizes; the one tie (GPU c135) is within window noise. At c100 msieve's higher E is misleading.
**Recommendation:** keep CADO as the only engine in `gpunfs.py`; no `--polyselect-engine` option, because no
configuration beat it beyond window noise and the extra engine would need its own watchdog and norm tuning. If
one is ever added: external SIGINT at the budget, `stage1_norm` tuned per size for the GPU, 45/40/15 stage-1/nps/npr split.
Evidence limits: c150 has one window, c110 GPU one, hybrids are 1-3 windows; msieve's `min_evalue`
and stage 2 norms were not tuned.

## 5. Changes and tests
`gpunfs.py` `_root_opt` + `ROPT_TS_PER_POLY` (new c120 point 18, c135 27, c110 5.5): small first batch, rate-based
tail skip, hard kill of a late batch once a polynomial exists (`ropt_batch_size`, `ropt_skip`, `ROPT_GRACE_*`).
Re-run of the CADO engine (same polynomials): c110 38.1 s vs 34.2 s budget (+11%, was 33.6), c120 91.3 s vs 82.8 s
(+10%, was 108/102/86), c135 479.5 s vs 499.8 s (was 526): same Murphy E and yield (`followups.log` (d)).
`test_gpunfs.py`: 28 tests pass, 6 new (batch rules, c120 cost point, kill with and without a printed block; a fake
`polyselect_ropt`). RUNBOOK "Polynomial selection budget" updated.
Open: the budget is still soft by +10% grace; c150 and the c183+ sizes have no msieve data.
