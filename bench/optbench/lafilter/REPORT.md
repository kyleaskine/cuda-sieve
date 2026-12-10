# After the GPU siever: msieve filter / LA / sqrt vs sieve time (RTX 3070 host, 2026-12-06)

Host: 16 hw threads, 62 GB RAM, one RTX 3070 (8 GB). Siever: a build of the final suite binary, `--pipeline --cofactor`, suite flags, consecutive 1M-q chunks (`sieve_range.sh`), GPU lock per chunk. msieve CPU = `third_party/msieve` (059b79e, CUDA only in poly-select stage 1). msieve GPU LA = `third_party/msieve-cuda` (branch msieve-lacuda-nfsathome, 0f25603, CUDA=86; recipe `build_msieve_cuda.sh`). Raw: `stages.tsv`, `sieve_times.tsv`, `scal_partial.tsv`, `logs/`. Load recorded in every row. A niced 4-thread CADO polyselect and the agent's own sieve chunks ran during the c110/c135/c143 CPU runs (load 6-9 on 16 threads). The c110 "quiet" numbers are from the earlier SUMMARY.md run.

## 1. Measured (seconds)

| job (lpb, I) | sieve to first success (last failure) | raw / unique (dups) | nc1 | matrix | nc2 CPU -t8 (build+Lanczos) | nc2 GPU (build+Lanczos) | nc3 | CPU post/sieve | GPU-LA post/sieve |
|---|---|---|---|---|---|---|---|---|---|
| c110 (26/27, I13) | 99 | 9.53M / 7.41M (22%) | 68 (51 quiet) | 253,378 | 79 (12+67) (43 quiet) | 10 (4+6) | 25 (11 quiet) | 1.7 | 1.0 |
| c135 (29/30, I13) | 1733 (1357) | 50.9M / 42.8M (16.0%) | 362 | 1,869,359 | 2759 (89+2669) | 859 (32+826) | 295 (2 deps) | 2.0 | 0.87 |
| c143 (30/30, I14) | 3593 (3278) | 70.3M / 56.9M (19.2%) | 456 | 2,725,939 | 5599 (129+5469) | 2167 (60+2105) | 206 (1 dep) | 1.74 | 0.79 |
| c147 (29/30, I14) | 5004 (4455) | 57.4M / 52.4M (9.0%) | 486 | 3,278,116 | ~8350 extrap. (130+8223) | 3011 (72+2937) | 1580 (6 deps) | 2.1 | 1.0 |

- Error on sieve time is one chunk (190-560 s). Full-run sieve cost per unique relation is 1.34x (c135), 1.41x (c143) and 1.13x (c147) the suite's short-band figure.
- Sieve start q: c135 6M, c143 8M, c147 22M (suite qstart). q reached: c135 15M, c143 18M, c147 29M.
- c147 CPU LA is a 15-min partial run (9.1% of Lanczos) extrapolated to 8,223 s. The same method on c135 gave 2,604 s against the full run's 2,669 s. All other rows are complete runs.
- c135, c143 and c147 factored: the two `-nc3` primes multiply to N (`*.factors.txt`). c110 gave the recorded p55 factors.
- `-nc1`: duplicate removal 170-230 s (single thread), singleton removal 140-240 s, merge and cycles 40-80 s.
- `-nc3` is single-threaded, 150-265 s per dependency. Each dependency succeeds with p about 1/2; c147 needed 6 (unlucky). `dep_first/dep_last` allows parallel runs.
- Memory: `-nc1` RSS 1.6 / 2.2 / 2.1 GB (31-36 B per raw relation); CPU `-nc2` 0.9-1.3 GB; GPU `-nc2` host 3.8-4.5 GB, VRAM 1.3 GB (c135) and 2.0 GB (c143), about 7 B per nonzero.

## 2. Thread scaling (CPU)

| | -t1 | -t4 | -t8 | -t16 |
|---|---|---|---|---|
| c110 nc2 Lanczos s | 121 | 99 | 67 | 55 |
| c135 nc2 Lanczos implied from 5-7 min partial runs (full -t8: 2669) | - | 2338 | 2604 | 2069 |
| c110 nc1 total s | - | 68 | 68 | 67 |

Lanczos is memory-bound. `-nc1` does not scale with threads. Host load varied 3-11 across these runs.

## 3. GPU LA (msieve-cuda) on the 3070

Same matrices and dependencies as CPU, GPU used under the lock. Lanczos CPU -t8 vs GPU: c110 67 vs 6 s (11x); c135 2669 vs 826 (3.2x); c143 5469 vs 2105 (2.6x); c147 8223 (extrapolated) vs 2937 (2.8x). Matrix build is also faster on GPU (4 vs 12 s at c110, 72 vs 130 s at c147). GPU time grows about N^2.45 vs about N^1.9 on CPU. The matrix stays resident in VRAM: 8 GB holds about 1.0G nonzeros, a matrix of about 10M columns (c165-class). Beyond that there is no GPU LA on this card.

## 4. Extra relations (+9-11% sieve)

| job | extra sieve | unique | matrix | CPU Lanczos (implied) | change |
|---|---|---|---|---|---|
| c135 | +188 s | 46.7M | 1,621,864 | 1,552 s (was 2,669) | -42% |
| c143 | +317 s | 61.5M | 2,331,696 | 3,622 s (was 5,469) | -34% |
| c147 | +546 s | 57.3M | 2,788,181 | 5,249 s (was 8,223) | -36% |

## 5. Projections (not measured; `projection.py`, output in `projection_output.txt`)

Inputs: docs' raw targets (c183 350M, c194 650M, snfs240 280M, AS276 1.671B finished, c220 2.2B unvalidated); unique fraction 0.75-0.80; sieve = unique x suite ms/urel x 1.25; matrix N = (0.024-0.040) x (pi(2^lpbr)+pi(2^lpba)); CPU Lanczos = c143 x (N/2.73M)^1.9; nc1 7 us per raw relation. Check at c147: model CPU Lanczos 7,770 s vs 8,223 measured, GPU 3,300 vs 2,937 measured; N/P and the sieve factor are off 20-60% there, so treat as within 2-3x. The same model gives 235M relations for a published 240-digit GNFS record (published: 282M).

| job | GPU sieve | nc1 | N (M) | CPU LA -t8 | GPU LA | nc3 | CPU post/sieve | GPU-LA post/sieve |
|---|---|---|---|---|---|---|---|---|
| c183 | 4.9 d | 0.7 h | 7.4-12.4 | 10-27 h | 7 h if N=7.4M; no at 12M | 0.2-0.3 h | 0.09-0.23 | 0.06 |
| snfs240 | 32 h | 0.5 h | 7.4-12.4 | 10-27 h | 7 h if N=7.4M | 0.2-0.3 h | 0.35-0.88 | 0.24 |
| c194 | 16 d | 1.3 h | 14-24 | 1.5-3.9 d | no (9.6-16 GB) | 0.4-0.7 h | 0.10-0.25 | n/a |
| AS276 | 90 d | 3.2 h | 45-75 | 13-35 d | no (30-50 GB) | 1.3-2.1 h | 0.15-0.38 | n/a |
| c220 | 203 d | 4.3 h | 54-90 | 18-49 d | no (36-60 GB) | 1.5-2.5 h | 0.09-0.24 | n/a |

- A down-scaled partial run was not attempted: partial sets fail singleton removal (RUNBOOK; seen here at 80% of the success count) and give no matrix to time.
- RAM for nc1 at 31-36 B per raw relation: c194 about 22 GB (fits), AS276 52-60 GB (marginal), c220 68-79 GB (does not fit 62 GB without `filter_mem_mb`).

## 6. Crossover and recommendations

**Crossover:** CPU post-processing = sieve time at about c150-c160, interpolated between measured c147 (ratio 1.9-2.1) and projected snfs240 (0.35-0.9); no job was run in between. Below the crossover CPU post-processing is the longer stage, by 1.7-2.1x at -t 8. At c183 and above the sieve dominates (CPU post is 0.1-0.4 of sieve).

Ranked recommendations:
1. Productise GPU LA (msieve-cuda) for jobs up to about c165. It holds the GPU lock for the whole LA and does not overlap the same job's sieve. Lanczos speedup over CPU -t8 is 11x at c110, 3.2x at c135, 2.6x at c143, 2.8x at c147, shrinking as the matrix grows.
2. Oversieve about 10% beyond the first success: it cuts matrix size 13-15% and CPU Lanczos 34-42% (section 4). First success needed about 0.93x CADO's `rels_wanted` (c135 51M raw vs 55M, c143 70M vs 78M), so target about 1.0x.
3. Run `-nc3` dependencies in parallel (`dep_first=X dep_last=Y`, 4-8 processes). `-nc3` is single-threaded and costs 150-265 s per dependency; c147 spent 1,580 s on 6 sequential dependencies. Worth up to 3-6% of sieve time at c135-c147. Not measured in parallel.
4. Filtering (`-nc1`, 360-500 s) is single-thread bound: duplicate removal 170-230 s, singleton removal 140-240 s. Siever-side dedup or parallel-readable output would help. It only matters up to about c150.
5. More CPU threads will not help Lanczos.
6. For c183 and above, keep optimising the siever: it is 80-95% of wall time in the projections.

Caveats: single runs; CPU rows carry load 3-9; c147 CPU LA extrapolated; sieve times include 3-10 s per-chunk startup; large-job rows are projections.
