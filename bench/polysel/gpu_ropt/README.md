# gnfs-gpu-lab's `gpu-ropt` on our pools (RTX 3070 + i5-12600KF, -t 8), 2026-12-08

Source: <https://github.com/hakancet27-dotcom/gnfs-gpu-lab> at `52c4284` (LGPL-2.1+ for `src/`).
Not vendored here; `build.sh` clones the pinned commit into `third_party/src/` (git-ignored) and
builds a side binary `third_party/work/gpu_ropt/polyselect_ropt_gpu`. Raw logs:
`third_party/work/gpu_ropt/runs/` (git-ignored); small tables in `data/`.

## What the repo claims, and what it is
- **The polynomial-selection component is a speed-up of CADO's root optimisation, not a better
  polynomial search.** `gpu-ropt` replaces `polyselect/ropt_stage2.cpp`: the stage-2 / tuning
  root sieve, which in CADO's default path is always 1-D (`Amax = 0`), runs as a CUDA kernel, and
  the tuning stage's alpha + MurphyE are batched on the GPU (FP64; primes where p | disc(f)
  go back to the CPU). Their own tables show **identical MurphyE** to stock (`parity_8of8=True`,
  1.93x wall at c210 degree 6 on an RTX 5060, 2.18x on an H100).
- The "+78.68% E′" (a published record-size polynomial) compares a 251-candidate search (`gps1`, their GPU
  size-opt stage 1) with an 8-candidate stock run. Their own paper (§8) excludes it from the
  comparison against a mature pipeline. The "0 vs 6 polynomials in a 60 s race" is
  `polyselect_ropt` printing a block per finished candidate (our COMPARISON.md §1/§5).
- `gps1` is **not in the repo** (only a build target in their `cado-nfs-public` tree), so the
  stage-1 half cannot be reproduced from what is published.
- Most of the repo is sieve work on a different siever (`glas-gpu`). Its two kernel ideas
  are already in ours: Opt 3A (exact divisibility by multiplicative inverse in resieve) =
  our TD row 60 (Granlund-Montgomery, `bench/td.cuh:1212`); Opt 3B (bit-width-split
  primality queues) ~ our per-side `mz<L>` cofactor width (`bench/cofac.cuh:10-40`, where
  the measured cost of the wider width was 0.64% of wall). This comparison rests on their
  README/paper descriptions against our code; their `sieve_core_gpu_opt.cu` (4.6k lines) was
  not read, and their chunk-size and `GLAS_FLT_HOST_MR` findings (specific to `glas-gpu`)
  were not assessed.
- Their sieve benchmarks use public challenge numbers, which this repository does not use as
  inputs. **Nothing of theirs was run** apart from the
  `gpu_ropt` kernels in our side binary on our own pools; no `phase4_h100` suite, app or
  scripts.

## Does it apply at our sizes (degree 5, c100-c150)?
- Degree 5 goes through `ropt_linear_deg5`; all its tune calls pass `Amax = 0`, so
  `len_A == 1` and the GPU path runs (only `ropt_linear_deg34` uses a 2-D region).
- Our profile matches theirs: tuning is 85-93% of root-opt thread time from c110 up (45% at
  c100), stage 1 ~0-2%; stage 2 sieving is the rest (all saved logs, `polyselect.ropt.*.log`).

## Port
Mechanical: their file is our `ropt_stage2.cpp` from an older CADO with `throw cado::error`
→ `exit(1)`; lines 1-866 differ only in that. `build.sh` splices ours (1-855) + their GPU
part (867-1734), restores the one throw, and compiles with CADO's own `-Werror` flags and
`nvcc -arch=sm_86`, linking CADO's existing objects (the CADO build is untouched).

## Results (our pools from bench/polysel runs, the driver's exact arguments)
**Parity** (`GPU_ROPT_VERIFY=1`, `data/verify.txt`): c110 7,019 MurphyE evaluations and c135
253,367, **0 mismatches** (max rel. err 7.7e-14 / 1.7e-11); 67 sieve blocks each, 0 score
mismatches (2 tie-order j differences at c110).

**Speed**, wall, both engines pinned to the P-cores (`taskset -c 0-11`), alternating runs
(`data/ab_pinned.txt`, `data/ab_c150_pinned.txt`):

| pool | stock | gpu | speed-up | best E (both) |
|---|---|---|---|---|
| c110, 8 cands, e3, 3 reps | 3.61 s | 1.00 s | **3.6x** | 5.407e-06 |
| c120, 8 cands, e5.5, 3 reps | 9.08 s | 2.72 s | **3.3x** | 3.524e-06 |
| c135, 32 cands, e10, 3 reps | 64.5 s | 25.2 s | **2.6x** | 1.825e-06 |
| c150, 32 cands, e25, 1 rep | 379.1 s | 214.0 s | **1.8x** | 6.368e-07 |

Spread of the pinned reps < 3%. The speed-up falls with size because the GPU removes stage 2
(c150: 144 → 10 thread-s) but tuning stays mostly on the CPU (`sopt_local_descent`,
`compute_fuv_mp`, packing, ramified primes): c150 tuning 2550 → 1482 thread-s, c135 405 → 167.

**Separate finding: unpinned stock root-opt is bimodal.** Same input, same machine, idle:
c120 thread time 37 or 67 s (wall 9 or 19 s), c110 12.8 or 21.8, c135 458 or 680; slow in 6 of
11 unpinned stock runs at c110-c135 (`data/ab_unpinned_c135_c150.txt`,
`data/c120_cpu_placement.txt`). The driver's own post-fix batches
(`new_c1*/logs/polyselect.ropt.*.log`) ran in the slow mode: 21.87 / 67.21 / 679.0 thread-s
against 21.79 / 67.10 / 679.7 in today's slow runs. Pinned to CPUs 0-11, stock was fast in
all 11 runs. The cause is not known: none of the pinned layouts tried reproduces it (4 P-cores
with HT 40 s, 6 P + 2 E 37 s; only all 8 threads on the 4 E-cores is slower, 262 s). The GPU
binary is not bimodal (c135 unpinned 24.3/24.4 s). **Pinning `polyselect_ropt` is a
GPU-free candidate in its own right**, worth about as much as the port when the slow
mode hits (below).

**Quality: equal.** Best polynomial identical in every run. Per-candidate outputs are *not*
reproducible in stock CADO itself: two identical stock runs at c135 disagree on 3 of 32
candidates by up to 4% (`data/c135_per_candidate_E.txt`); GPU runs differ from stock on 1-4
candidates within that spread, sum of E 4.9708e-05 between stock's 4.9693e-05 and 4.9741e-05.
The GPU binary was deterministic across its own repeats (verify mode, which changes timing,
was not).

## What it is worth to us
Measured against **pinned** stock, from the driver's post-fix runs (COMPARISON.md §5;
batch start/end times in `new_c1*/logs/polyselect.ropt.*.log`): root-opt wall c110 13 s,
c120 19 s (the 8-candidate batch; the killed 1-candidate batch not counted), c135 111 s.
Those ran in the slow mode; scaled to pinned stock by the thread-time ratio on the same pools
(0.59 / 0.56 / 0.67) they are ≈ 7.6 / 10.6 / 74 s. The GPU's speed-ups above save ≈ 5.5 / 7.4 /
45 s, i.e. **≈ 1.9% / 1.1% / 1.1% of a whole job** (job ≈ budget / 0.12 = 285 / 690 / 4165 s).
c150 has no post-fix driver run; at the `ROPT_SHARE` cap (25% of a 3256 s budget, scaled to
pinned) the saving is ≈ 300 s, **≈ 1.1%**. The planner's cap bounds root-opt at 3% of a job, so
no size can gain more than ~2%. Spending the saving on stage 1 instead is worth less (+9-11% E
per 3x effort). Pinning stock alone recovers ≈ 5 / 8 / 37 s (≈ 1.9% / 1.2% / 0.9%) whenever the
slow mode hits, with no new code beyond a `taskset` prefix.

## Recommendation
**Optional, low priority.** The port is correct and cheap to build, but at ≈ 1-2% of a job it
competes with a one-line pinning fix of similar value. Order:
1. Pin `polyselect_ropt` to the P-cores in `gpunfs.py`. **Done 2026-12-08** (`ropt_pin_cpus`,
   `--no-ropt-pin`): three driver polyselect runs at c120 (`bench/polysel/cado_run.py`) ran
   pinned to `0-11`, batch of 8 at 42.2 / 42.3 / 37.4 thread-s (unpinned driver run: 67.2), stage
   72.7 / 72.7 / 77.2 s against the 82.8 s budget (was 91.3 s), Murphy E 3.524e-06 each time.
2. Only if polyselect time still matters after that, add an opt-in `--ropt-gpu`: run
   `polyselect_ropt_gpu` under the GPU lock, fall back to stock on any non-zero exit
   (`CUDA_CHECK` aborts), GPU cost points in `ROPT_TS_PER_POLY` (pinned thread-s per
   candidate: c110 1.0, c120 2.7, c135 6.3, c150 53.5), saving taken as a shorter stage, then
   one end-to-end job to confirm the saving and the factors.
Keep `build.sh`'s splice checks: a CADO update that moves `ropt_stage2.cpp` makes the build
fail loudly instead of silently mixing versions.
