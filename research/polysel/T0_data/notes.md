# T0 data campaign: notes (timestamps are local, 2026-12-09)

## Pre-registration (written 00:45, after one trial composite T0c110_00 had been run end to end to test the scripts; its outputs were deleted and re-made by the campaign run of 00:36-00:42, so the numbers below are only used to size the work)
This is a measurement campaign. No hypothesis is tested here. What is recorded, and the stop rules of the brief:
* 24 composites per size (c100, c110, c120), id `T0c<D>_<II>`, in `research/polysel/data/composites.tsv` (p, q, N, digits, seed; primes from `random.Random(seed)` + `gmpy2.next_prime`, 40-round check; none of numbers.tsv / oracle).
* Search = the driver's own `gpunfs.NFSRun.polyselect()` (same CADO stage 1 + size optimisation under cado-nfs.py, same plan, same `polyselect_ropt` pinned to the P-cores) at the 1x budget `polyselect_budget(d)` (15.0 / 34.2 / 82.8 s at c100 / c110 / c120). The only hook is a wrapper of `gpunfs.best_sizeopt` that records when the size stage ended; after the driver returns, the whole pool of size-optimised candidates is read from the kept stage-1 upload files (every distinct candidate CADO printed; CADO's own nrkeep heap is server-side and does not discard anything in the files).
* Root optimisation of the table: the best M candidates by size score (exp_E, lower is better; M = 60 at c100 and c110, 40 at c120) plus 20 candidates drawn at random (seed `T0-ropt-<id>`) from the rest of the pool, so that the size-score versus E relation is not only seen in the top slice. Same tool, `-ropteffort`, `-area/-Bf/-Bg` as the driver. Stored per candidate: size exp_E, lognorm, skew, alpha (of the size-optimised polynomial, from the ropt log), root-optimised poly, its lognorm, exp_E, alpha, real roots, CADO's printed MurphyE, the common-evaluator E (`psel.murphy`: CADO `skewness` then `score` at the driver's area/Bf/Bg), size rank (in the whole pool), E rank (among root-optimised).
* Yield: for each composite 15 candidates with the highest E and 5 drawn at random (seed `T0-yieldpick-<id>`) from the other root-optimised candidates, run with `bench/polysel/yield.py` (through `scripts/yieldwrap.py`, which only changes the number lookup) on the size's fixed q band (c100 180000, c110 100000, c120 100000 q from the row's qmin). The yield wall used for sec_per_urel is the bench's own "driver wall clock" line (it excludes the lock wait; yield.py's own wall, which includes any lock wait, is stored as well). The first composite of each size repeats its top-3 yield once (determinism check; COMPARISON.md quotes 0.3% time noise).
* Stop rule: abort a size if more than 20% (more than 4 of 24) of the composites fail to give 15 usable (root-optimised, E known) candidates. Report if a c110 yield run takes much longer than 40 s (it takes about 24 s) and continue unless the size exceeds 6 GPU-hours.
* Not compared, no thresholds: analysis belongs to T1 and T2.

## Method notes
* The CADO pool is a random-process output: two runs of the same composite (T0c110_00, the trial and the campaign run) gave pools of 3659 and 3390 distinct candidates with the same best driver polynomial (E 5.478e-06). The search is not bit-reproducible; each composite is run once and its pool is stored (`raw/<id>/pool.jsonl`, stage-1 files kept in `raw/<id>/stage1_files`).
* yield relation files are 266 MB at c110 and are deleted after counting (unique (a,b) pairs, raw lines); relations were not passed to the CPU verifier here, since the yield is a rate measurement of the sieve on a fixed band, as in bench/polysel; no factorisation is attempted.
* The campaign process itself runs unrestricted (CUDA needs address space); CPU subprocesses (CADO stage 1, `polyselect_ropt`) run under `ulimit -v 8388608; timeout; nice -n 19`.
* Other agents (T1 etc.) may load the CPU or take the GPU lock during my runs; `host_load1` is stored in search.json, and the yield `wall_bench` excludes lock waiting.

## Log
Raw campaign log: `raw/campaign.log` (one line per search, ropt and yield).

## c110 finished (2026-12-09 04:31; campaign 00:36 - 04:31, 24 composites, 0 failures)  -- READY FOR T1/T2
Table: `raw/c110.jsonl` (1920 lines = 24 composites x 80 root-optimised candidates; 480 have a measured yield: 360 `yield_kind=top15`, 120 `rand5`).
Per-composite table: `raw/c110_composites.json` (stage walls, pool size, driver E). Rebuild at any time: `python3 scripts/aggregate.py 110`.
Commands: `./run.sh 110 560` (one call, resumable; 36 calls), `python3 scripts/aggregate.py 110`.

Fields per line (candidate): `id` (composite), `N`, `digits`, `pool_index` (0-based rank by size exp_E in the whole pool), `size_rank` (1-based, same), `pool_size`,
`sample_kind` (`top` = one of the best 60 by size score, `random` = one of 20 drawn at random from the rest of the pool; seed `T0-ropt-<id>`),
`in_driver_ropt_set` (the driver itself root-optimises its best `nrkeep`=12 by size score; these are those),
size stage: `size_exp_E` (the score CADO prints after size optimisation, lower = better), `size_lognorm`, `size_skew`, `size_alpha` (alpha of the size-optimised polynomial, from the ropt log), `size_poly`;
root-optimised: `ropt_poly` (n, c0..c5, Y0, Y1, skew), `ropt_lognorm`, `ropt_exp_E`, `ropt_alpha`, `ropt_rroots`, `E_cado_print` (MurphyE printed by polyselect_ropt, its own skew),
`E` (the common evaluator: CADO `skewness` then `score` at the driver's area/Bf/Bg), `skew_common`, `E_rank` (1 = best E among the 80), `size_rank_in_ropted`;
yield (only when `yield_kind` is set): `yield_unique`, `yield_sec_per_urel` (bench "driver wall clock" / unique relations, first rep), `yields` (all reps with raw, unique, wall_bench, wall_yield_py, urel_per_q, rc_bench);
composite-level copies: `budget_1x`, `wall_stage1_sopt`, `wall_driver_ropt`, `wall_ropt_table`, `driver_E` (E the driver's own search returned for this composite; the driver's choice = best E among its `in_driver_ropt_set` candidates).
Yield selection per composite is in `raw/<id>/yield_sel.json` (15 top by E, 5 random from the other 65 root-optimised candidates, seed `T0-yieldpick-<id>`).

Measured (this session, from `scripts/aggregate.py 110`):
* Search at the 1x budget 34.2 s: wall of the driver's own `polyselect()` 33.8 s mean (sd 2.4, range 27.6-37.6); size stage 24.7 s (sd 0.6); driver root-opt 9.1 s (sd 2.5); the size stage ended because CADO finished its 30-coefficient range on 14 of 24 composites and because the size-opt share of the budget was spent on the other 10 (`driver_stop` in search.json). CORRECTION of an earlier draft of this line that said "every composite".
* Pool of distinct size-optimised candidates per composite: mean 3631 (sd 150, range 3331-3844).
* Table root-opt of 80 candidates: 57.9 s mean wall (sd 4.6, range 48-67), -t 8 pinned to P-cores, all 1920 succeeded.
* Yield run: 24-25 s each (bench "driver wall clock" mean 23.49 s, sd 1.08, max 32.6), so the 40 s estimate in the brief is a 1.7x overestimate; about 3.3 GPU-hours for the 24 x 20 runs + 3 repeats at c110. Whole campaign for this size 3.9 h wall.
* Determinism: top-3 of T0c110_00 run twice: unique relations identical (2299465, 2089555, 2280242), wall_bench differs 0.4-0.8% (23.12/22.94, 23.37/23.27, 24.31/24.19 s).
* Yield band: 100000 q from qmin 240000 (yield.py default for c110). sec/urel range over the 480 yields: 9.11e-06 - 2.85e-05.
* Driver E over the 24 composites: 5.06e-06 - 5.89e-06; the best E in the 80-candidate table is 1.0098 x the driver's on average (equal on 18 of 24, up to +7.1%).
* `E_cado_print` and common-evaluator `E` agree to 0.04% at most (mean 0.006%): the skew from `polyselect_ropt` is already the `skewness` optimum.
* A quick look (not analysis, not pre-registered): ratio sec/urel of the E-best candidate over the best of the top 15 by yield: mean 1.0154, max 1.0895.
Pitfalls for the analysis: the pool is a random CADO output (not bit-reproducible, T0c110_00 gave 3659 then 3390 candidates in two runs), so the table is one realisation per composite; `random` candidates have low E and are the only ones that cover the size-score range beyond the top 60; the 1x driver search has only 30 leading coefficients, so one search window per composite; `host_load1` is about 3 at the end of the search because of my own CADO threads.

## c100 and c120 finished (c100 04:32-07:29, c120 07:29-11:53; 24 composites each, 0 failures)  -- raw/c100.READY, raw/c120.READY
Tables: `raw/c100.jsonl`, `raw/c120.jsonl`, `raw/c<D>_composites.json`; same fields as c110. Counts and stage walls: `raw/summary_counts.txt`, `raw/summary_extra.txt` (both produced by `scripts/aggregate.py 100 110 120` and the inline script of the last step; numbers below are copied from them).
Differences from c110: candidates root-optimised per composite are 80 at c100 (60 top + 20 random; the c100 pool has only 864-1120 candidates) and 60 at c120 (40 top + 20 random); yield band c100 180000 q, c120 100000 q.

| size | budget 1x | search wall (driver polyselect) | size stage | driver ropt | table ropt (80/60 cands) | pool of size-opt candidates | yield wall per run | yield GPU-h (483 runs) | driver E mean |
|---|---|---|---|---|---|---|---|---|---|
| c100 | 15.0 s | 16.0 s (sd 2.0) | 11.0 s | 4.9 s (sd 2.0) | 34.3 s (sd 3.8) | mean 993 (864-1120) | 18.28 s (sd 1.30) | 2.45 | 1.272e-05 |
| c110 | 34.2 s | 33.8 s (sd 2.4) | 24.7 s | 9.1 s (sd 2.5) | 57.9 s (sd 4.7) | mean 3631 (3331-3844) | 23.49 s (sd 1.08) | 3.15 | 5.412e-06 |
| c120 | 82.8 s | 82.6 s (sd 4.1) | 62.1 s | 20.5 s (sd 4.1) | 120.4 s (sd 10.6) | mean 4571 (3718-5484) | 21.84 s (sd 0.61) | 2.93 | 3.358e-06 |

(driver_stop: at c100 and c120 all 24 searches ended on "size-opt share of the budget spent"; at c110 14 ended when CADO finished its range, 10 on the share.)
Determinism (top-3 of the first composite, run twice, same candidate, same q band): unique relations identical in all 9 pairs (c100 1892267/2049885/2081019, c110 2299465/2089555/2280242, c120 1520927/1439843/1452719); wall_bench differs 0.2-1.8% (c100 0.2-0.6%, c110 0.4-0.8%, c120 0.6-1.8%).
No yield run returned rc != 0. Longest yield wall_bench 36.0 s (c100), 32.6 s (c110), 29.2 s (c120): runs above 1.3x the mean exist (perhaps other agents' CPU load; the bench wall excludes lock waiting) and are in the table with their wall; sec_per_urel is computed from bench wall, so T1/T2 should use `yield_unique` as the primary yield and treat the wall as noisy (0.3% in the quiet case).
Quick look, not analysis and not pre-registered: sec/urel of the E-best candidate over the best of the 15 yielded top-by-E candidates, mean (se of the mean over 24 composites): c100 1.0188 (0.0069), c110 1.0154 (0.0049), c120 1.0088 (0.0047); the E-best candidate is also the best by yield in 14, 13 and 19 of 24 composites.
GPU time: 483 runs per size, bench wall 2.45 / 3.15 / 2.93 GPU-hours, all under the 6-hour-per-size limit; GPU lock taken by yield.py for each fbgen and bench call (never held across two runs).
Disk: raw/ is 376 MB; the 266 MB relation files per yield run were removed after counting.
Not done: relations were not run through the CPU verifier (rate measurement only, see Method notes); no composite was factored (no factor-recovery claim is made here); alpha is stored for the size-optimised and the root-optimised polynomial from CADO's own log, E' (D2) is not computed here (T1).
