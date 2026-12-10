# Baseline profile — bench.base (commit 8bba396, GPU_ARCH=native sm_86), RTX 3070 8 GB

Measured 2026-12-04 with `bench/optbench`. Build: `make -C bench GPU_ARCH=native -j8`.
`make -C bench check`: **all gates passed** (ckpt, stop, tuned 102/102, tunecheck 146/146,
multest, xftest, cofcheck golden test, chunksim, fbgencheck, sqgencheck, walkcheck, slabcheck,
fbtest on oracle/c183.fb1). The only FAIL lines are the chunk-controller *control* that must fail;
3 SKIPs need a special `-DCOF_CHUNK_HARD_FLOOR` build. c183.fb1, c147.roots1, c194.roots1.m16
regenerated and match `oracle/MANIFEST.sha256`.

## Suite (suite.tsv) and noise floor

All runs `--pipeline --cofactor --no-tuned` with FB caches. Wall includes startup.
Noise = (max-min)/median of 3 A-vs-A runs per arm (6 runs/job), run 1 (`out/20261204-112939-ab`).
c135/c143 rerun on a quiet host with `--warmup 1` (`out/20261204-125148-ab`).

| job | params | q range | wall s | uniq rels | ms/urel (wall) | ms/q | rel/q | startup s | peak VRAM | noise |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c135 | I13 J4096 r13 mb13, side 1, λ 1.89/1.94 | 6.0M +25000 q | 84.0 | 2,380,796 | 0.0353 | 3.35 | 96.5 | 0.45 | 0.67 GB | 2.7% → **0.6%** |
| c143 | I14 J4096 r13 mb13, side 1, λ 1.905/1.94 | 8.0M +15000 q | 89.3 | 1,743,903 | 0.0512 | 5.92 | 117.1 | 0.47 | 0.89 GB | 4.4% → **0.5%** |
| c147 | I14 (J8192) | 22.0M +8000 q | 87.3 | 840,272 | 0.1039 | 10.83 | 105.2 | 0.69 | 1.37 GB | **0.3%** |
| c183 (.poly) | I15 (J16384), 1 slab | 120M +1100 q | 85.6 | 51,503 | 1.662 | 75.9 | 46.8 | 2.1 | 4.37 GB | **0.5%** |
| c194 | I16 (J32768) = NFS@Home 16e, 4 slabs | 150M +300 q | 88.1 | 27,460 | 3.211 | 280.1 | 91.5 | 4.1 | 5.03 GB | **0.4%** |
| AS276 (C208) | I17 J32768 (A=32, production), 8 slabs | 200M +90 q | 86.0 | 9,252 | 9.30 | 907.5 | 102.8 | 4.4 | 4.95 GB | **0.6%** |
| snfs236 | I14, `--sq-side 0` (reconstructed job) | 60M +4500 q | 89.8 | 265,197 | 0.3385 | 19.39 | 58.9 | 2.5 | 2.16 GB | **0.4%** |

Everything fits 8 GB at production geometry (largest: c194 5.0 GB, AS276 4.9 GB); no geometry
was reduced. Relation files were byte-identical across all 42 runs (deterministic), and
`--check-relations` passed on every job.

Noise notes: the first pass's c135/c143 spread came from the first runs (c143: 93.0, 91.8, then
~89.2 s) while a compile was running on the host (15-min load 1.9); the small jobs are the
host-sensitive ones. On a quiet host, with one warm-up run, they settle to ≤0.6%. Mitigations
built in: `--warmup N`, `load1_start/load1_end` and `gpu_temp_end` per row in summary.tsv (the
card runs power-capped at ~250 W, 73-83 °C; that did not show up as noise). Use ≥3 reps; treat
<1% deltas as noise unless all ABBA pairs agree. `ms/q` from bench has 2 decimals, which is
0.3% quantisation at c135 — prefer sec/urel.

**Startup is not worth optimising per run**: with no `--fb1` (in-process GPU FB generation)
startup is 0.55 s (c135), 4.6 s (c194), 5.0 s (AS276), vs 0.45/4.1/4.4 s with caches. It is
2-5% of a 90 s benchmark and negligible in a multi-hour band; judge changes on steady s/urel
unless they target startup.

## Where the time goes (nsys, `run.sh profile bench.base`, 25-40% of each band)

GPU busy (≥1 kernel running) over the steady window: **98.5-100% on every job**; idle 0.0-1.5%.
The host is not the bottleneck at any size on this card; kernels overlap (q-pipeline), so summed
kernel time exceeds wall. Shares below are **summed kernel time / wall** (they add to >100%).

| job | fill | apply(+norm) | resieve | TD/classify/emit | transform | intersect | cofac | s0 rec-scan | sum | idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c135 | 73.9% | 41.3% | 25.8% | 10.4% | 7.6% | 2.4% | 1.8% | 1.1% | 164% | 1.2% |
| c143 | 57.5% | 46.1% | 17.9% | 8.1% | 7.3% | 2.4% | 1.3% | 0.7% | 141% | 1.3% |
| c147 | 61.5% | 42.0% | 23.9% | 5.7% | 7.0% | 2.2% | 0.6% | 0.6% | 144% | 0.4% |
| c183 | 72.5% | 24.8% | 11.2% | 5.3% | 3.7% | 1.3% | 2.7% | 0.5% | 122% | 0.0% |
| c194 | 61.0% (s1 29.5, s0 31.5) | 31.4% | 24.8% | 8.1% | 1.3% | 3.0% | 1.8% | 0.4% | 132% | 0.0% |
| AS276 | 47.2% (s1 31.9, s0 15.3) | 48.7% | 4.2% | 12.0% | 0.4% | 1.3% | 1.1% | 0.2% | 115% | 0.0% |
| snfs236 | 62.5% | 23.1% | 30.1% | 8.9% | 12.9% | 1.6% | 8.6% | 1.2% | 149% | 0.2% |

Top kernels: one-slab jobs `k_fill_merged` (c183 55 ms/q of 76), `k_apply` + `k_apply_sparse`,
`k_resieve_scatter[_coarse]`; slabbed jobs `k_fill_atomic` (side 1) + `k_fill_s0_dyn` (side 0),
`k_apply` (AS276: 439 ms/q of 907, the single largest kernel in the suite),
`k_resieve_scatter_coarse` + `k_build_summary_g` (c194), `k_td_scan_subwarp_2x` +
`k_td_norm_and_div` (AS276 ~90 ms/q). Cofactorisation (`k_cofac_ecm`) is ≤3% except SNFS (8.6%).
Relation packing/writing is ~0. Host per-q (sieve tables, staging) 0.1-1.0 ms/q.

bench's own event-timed stage table (overlapping under --q-pipeline, from plain runs), ms/q:

| job | wall/q | transform | fill | apply | TD+classify wall | of which resieve | norms+TD | rank scan | cofac in-loop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c135 | 3.36 | 0.55 | 2.63 | 1.67 | 2.98 | 0.96 | 0.81 | 0.26 | 0.07 |
| c143 | 5.92 | 1.28 | 3.82 | 3.56 | 5.43 | 1.18 | 1.90 | 0.47 | 0.08 |
| c147 | 10.81 | 2.84 | 7.96 | 6.45 | 9.80 | 2.63 | 3.11 | 1.88 | 0.08 |
| c183 | 75.8 | 8.2 | 64.9 | 38.9 | 71.4 | 8.3 | 24.4 | 21.8 | 2.07 |
| c194 | 279.8 | 4.2 | 173.3 | 90.7 | 191.8 | 55.9 | 25.9 | 45.2 | 5.36 |
| AS276 | 905.1 | 3.6 | 429.9 | 456.2 | 347.9 | 29.4 | 329.1 | 58.8 | 10.29 |
| snfs236 | 19.39 | 4.65 | 14.15 | 8.25 | 17.00 | 5.83 | 3.53 | 3.70 | 1.69 |

## Surprises / leads
- `--slab-fill-ahead` is off on sm_86 ("on by default only on sm_120 ... bench/tune.sh to time
  it"): a free experiment for the slabbed jobs (c194, AS276) on this card.
- Under `nsys`, c135 hangs deterministically after ~8.5k special-q (relations .part stuck at
  101,441,536 bytes, GPU 0%, process in futex wait); 3,000 q profile fine, and plain runs of 25,000 q
  never hung (13 runs). Probably an nsys/CUPTI interaction, but unexplained. `run.sh profile`
  defaults to 25% of nq; runs have a timeout (`RUN_TIMEOUT`, 900 s) that also kills the
  nsys-orphaned target, and `flock -o` keeps children from inheriting the GPU lock.
- No SNFS job exists in the repo; snfs236 was reconstructed from RUNBOOK (alim/lpba/mfba assumed).
  `2,1147+` (SNFS 345 digits, deg 7) is in git history (`cadcf3c:oracle/slicecut-20261021/c1147.job`)
  but is outside the 100-250 digit target.
