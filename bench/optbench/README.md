# bench/optbench — fixed-suite timing and A/B harness

Measures **time to relations** for `bench --pipeline --cofactor` over a fixed
suite (C135 to C208 GNFS plus one rational-side SNFS), and compares two
binaries with interleaved runs and a correctness check. Everything GPU-side is
serialised with `flock -o $GPU_LOCK`
(set the `GPU_LOCK` environment variable; default `bench/optbench/out/.gpu.lock`), so several
processes can share the one card.

## Files
- `run.sh` → `optbench.py` (all logic). `suite.tsv` is the job table.
- `jobs/snfs236.job`: reconstructed SNFS job (see its header; alim/lpba/mfba assumed).
- Git-ignored: `bin/` (frozen binaries; `bin/bench.base` = baseline at 8bba396,
  `GPU_ARCH=native`, sm_86), `fb/` (factor-base caches), `out/<timestamp>-<mode>/` (runs).

## Commands
```sh
bench/optbench/run.sh list                         # the suite
bench/optbench/run.sh prep                         # build missing FB caches (fbgen_gpu)
bench/optbench/run.sh run  bench.base [--jobs c135,c183] [--reps N]
bench/optbench/run.sh ab   bench.base bench/bench [--jobs ...] [--reps 3] [--warmup 0]
bench/optbench/run.sh profile bench.base [--jobs ...] [--frac 0.4]   # nsys stage breakdown
bench/optbench/run.sh cmdline bench.base --jobs c194  # print the exact bench command
```
A binary is a path or a name in `bin/`. Freeze a candidate before testing it
(`cp bench/bench bench/optbench/bin/bench.myidea`) so a rebuild cannot change it mid-run.

## What a run does
`bench --pipeline --cofactor --no-tuned --poly JOB --logI L FLAGS --fb1 CACHE
--qrange QSTART: --nq N --relations out/.../ARM.rREP.rel`, wrapped in `flock`.
`--no-tuned` keeps a `~/.config/cuda-sieve/tuned.txt` from silently changing arms.
FB caches are used so the measurement is the sieve, not in-process FB generation;
the startup that remains (FB load, first-q TD verification, allocation) is reported apart.

## Metrics (`summary.tsv`, one row per run)
- `wall_s`: process wall incl. startup. `steady_s` = bench's `wall clock per q, COMPLETE` x nq
  (includes the final cofactor flush); `startup_s` = wall - steady.
- `rels` (lines), `uniq` (distinct `a,b`), `sec_per_urel` = wall/uniq (**primary**),
  `steady_sec_per_urel`, `rels_per_q`, `ms_per_q` (steady), `peak_vram_mib`
  (nvidia-smi poll every 0.5 s, whole card), `steady_vram_gb` (bench's own line), `rel_sha`.

## A/B mode
Reps run outer, jobs inner; rep 0 runs A then B, rep 1 B then A, ... (ABBA).
`report.txt` prints per job: median ms per unique relation for A and B (wall-based and
steady-state), % delta, spread = (max-min)/median per arm, median wall/startup, and
correctness: `identical` (byte-identical relation files), `same-set`, or
`DIFFER only-A x only-B y` (by `a,b`), `NONDETERMINISTIC` if one arm's reps differ, and
`verify B PASS/FAIL`: up to `--verify-sample` (200000) of B's relations re-checked by the
*baseline's* CPU verifier (`bench.base --check-relations`: every factor divides, both norms
rebuild, primes within lpb). Last line: suite geometric-mean delta. Duplicate rep relation
files identical to rep 0 are deleted unless `--keep-rels`.

## Reading results
Noise floor (A-vs-A, 3 reps) is in `baseline_profile.md`: 0.3-0.6% per job on a quiet host.
Use `--warmup 1` and check `load1_*` in summary.tsv: host load (e.g. a compile) inflates the small
jobs (c135/c143) by up to 4%. Prefer `steady s/urel` unless the change targets startup. Treat a per-job delta as real only
when it exceeds ~2x that job's spread and relations are identical (or the change is meant to
alter output, in which case judge by unique relations and verify PASS).
An optimisation that changes relations must be judged on `sec_per_urel`, never ms/q.

## Safety
Each run is killed after `RUN_TIMEOUT` s (default 900) so a hung run cannot hold the GPU lock;
the lock is taken with `flock -o`, so stray children never inherit it. Under nsys, c135 hangs past
~8.5k q (see baseline_profile.md), hence `profile --frac 0.25`.

## Adding jobs
Append a row to `suite.tsv` (c110 and snfs240 filled the two former slots),
run `run.sh prep`, time once with `run.sh run bench.base --jobs NAME`, and set `qspec` so a
run takes 60-150 s. Check `peak_vram_mib` stays well under 8 GB (RTX 3070).
