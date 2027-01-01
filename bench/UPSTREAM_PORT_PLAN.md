# Upstream Port Plan — PR #13 & Greg's Fork (`gchilders/cuda-sieve`)

Consolidated survey of the best speedups, algorithmic improvements, and
correctness/portability fixes from two external sources, audited against
`main` (`7fc9359`, 2026-12-21):

- **PR #13** (`MakerOfDopamine:pr/gpu-nfs-round`, fetched locally as
  `refs/pr/13`, tip `23f0be22`, branched off `88467db0` on 2026-12-10; closed
  so we can port the best ideas cleanly onto current `main`).
- **Greg's fork** (`greg/main` at `a8a8597`, `https://github.com/gchilders/cuda-sieve`,
  last synced 2026-12-15; also has `greg/hip-port` and `greg/metal-port`).

The two sources have **almost zero overlap** (the one shared item — skipping
barren degenerate special-q — is already merged via PR #10 / `2a0709a`):

- **PR #13** focused on **inner CUDA kernel micro-optimizations** (warp
  convergence, coalesced loads, small-L2 fill passes).
- **Greg** focused on **algorithmic, pipeline, and cross-card system
  optimizations** (hardware-tested on T4, V100, A100, RTX 4090, and H200)
  plus polynomial validation and Windows MSVC fixes.

Every item below is tracked in `bench/STATUS.md` (rows 77–84), which is the
authoritative record of what is true today; this file is the survey.

**Progress, 2027-01-01 (rows 77–80, 82, both halves of 83, and 81 closed; 84 open):**

- **Row 77 — GATED CLEAN, MEASURED, REFUTED on this card, and REVERTED out of
  the tree.** Every GPU gate passed (`abcheck` 36/36 identical, racecheck 0
  hazards), so the change is output-identical; but the quiet 4-round A/B puts
  wall within noise on all eight jobs (best −1.94%, `c183` +1.24%) against
  PR #13's −7% to −30% on an RTX 3070 — including **−0.17% at AS276 I17, where
  they measured −29.8%**. Their win was L2 traffic on a 4 MB-L2 Ampere card;
  the 5070's L2 already absorbs those loads. **The one real effect is
  `pl_reduce`**: `transform + plattice` −7.0% to −9.7% across every large job,
  proved equivalent over **2,162,235,895** cases (0 differ). Preserved as
  `work/port-r77/row77.patch` (applies cleanly) plus `bench.r77.fat`,
  `ab_r77.py`, `gate_r77.sh`, `sassconv.py`. Revisit on a small-L2 card, and
  `pl_reduce` was measured alone and PARKED: real on `k_transform` (-4.9% to -7.6%) but provably 0% on wall,
  since transform is only 1.3-4.8% of wall on the big jobs. See STATUS row 77.
- **Row 80 — items 1, 2, 3 and 6 DONE on CPU** (MSVC chains, negative leading
  coefficient, common-root validation, `rfb.c` `MAXLIMB`); item 5 was already in the tree;
  item 4 (ECM low-`B1` fold) is DONE: gated and committed as `6fa56f8`.
- **Row 78 (`>= 64`-SM fill threshold) — DONE, committed as `1d9fa30`.** The
  replay of c194 I16 on the 5070 caught finding 107's "+1–3%" having drifted to
  **+17.3% wall / +165.8% fill** (I15 still reproduced −5.24%), so the threshold
  went 64 → 100, protecting every 76–84 SM card (4080/5080) from a silent
  regression. Greg is still owed a `>= 64`-SM card for the win itself, and
  should be told his `FILL_ROWS_I16_MIN_SMS` anchor is stale.
- **Row 79 (pack all 4 read sites, incl. `PHASE=true`) — DONE, committed as
  `d280c9f`.** −5.90% AS276-I17, −2.15% AS276, −2.13% nfs, 72/72
  byte-identical, under the 40-register cliff, −583 load instructions. The
  dead-array trim stays separate: `sp` and `slp` are still needed on device.
  `work/port-861d21f/NOTES.md` (2026-12-27) confirmed **nothing remains** in
  PR #13's `861d21f` (Part A is `d280c9f`, Part C `k_build_summary_g` is moot
  under row 68's `fuse_prep`, and Part B `k_fill_s0_dyn` `__syncwarp` is inert
  at `logI 16` on `sm_86` and noise on `sm_120`).
- **Row 83 (startup slab calibration + L2-aware fill banding) — BOTH HALVES
  DONE (`8b06f79` + `4164dfc`), DEFAULT ON, GATED ON BOTH 2 MB AND 48 MB L2.**
  Greg's `slabcal.cuh` (`8b06f79`) landed with 6 muted-probe state leaks fixed
  (−17.9% at logI 15, −5.1% at logI 16 on 2 MB RTX 3060; declines 48/48 on
  5070). PR #13's `a63ed08` (`4164dfc`, `bench/fillrules.cuh`) landed on top
  with per-rung rule derivation inside `slabcal`, `__restrict` UB removed, and
  non-aligned `xmax` band tail fixed: **−8.4% at logI 16 / −1.1% at logI 15**
  on top of calibration on the 3060 (4/4 rounds, byte-identical), gated with
  `compute-sanitizer` memcheck×4 + racecheck (0 hazards) on 2 MB L2 and forced
  `abcheck` on the NFS@Home I16 job. Follow-ups (`work/port-a63ed08/PORT_NOTES.md`)
  show the pass cap of 4 is right and the 2 MB logI 16 optimum moved up to
  16384 rows/slab (−3.86% more, reachable via `--slab-j 16384` but above
  `SLAB_PERF_REGIONS = 32768`).
- **Row 82 (`--cof-async`: off-loop cofactor flush & checkpoint) — DONE, GATED
  CLEAN & INSTALLED, DEFAULT ON under `--pipeline --cofactor` (`bench/bench`
  `9abc8f59`, archived `work/port-r82/build/bench_r82_fat`).** Double-buffers
  only the 26 per-batch device buffers (`cofq_spare_bytes(Q)` = ~88 MB VRAM,
  0 MB pinned host RAM) on a persistent worker thread (`mutex` + `condvar`) and
  a low-priority non-blocking stream, placed after every sieve admission check
  with silent non-latching OOM degrade, wired into both Row 65's `pay_e14`
  deferred-`E[14]` growth site and the main flush site, and preserving Row 69's
  mixed-width state + watchdog `W.aux_phase` `fsync` visibility. 6-arch fat
  SASS is **153/153 byte-identical** (`600,466,332` B) vs Row 70; all CPU,
  targeted (`gate_r82.sh`: `SIGINT`/`SIGKILL` resume, `memcheck` ×3,
  `racecheck`, `PIPE_COF_ASYNC_NO_SPARE`, 5× repeat, `--target-rels` prefix),
  and permanent GPU gates passed (`abcheck` 43/43, `cofcheck`, `fillcheck` 6/6,
  `qhcheck` 16/16, `tunedgate` 48/48). 4-round interleaved A/B on RTX 5070
  (48/48 `[IDENT]`) won 6/6 jobs with `0.0 ms` host wait per flush (`c135`
  −1.00%, `c183` −1.02%, `c194` −0.89%, `c194 --no-q-pipeline` −0.60%, `nfs`
  −0.19%, `AS276` 4L mixed −0.64% 4/4) while also taking slow-FS checkpoint
  `fsync` off the q-loop.
- Row 84 (`--instances`): not started. (Row 81 `--sym` is no longer parked:
  it LANDED 2026-12-31 in `696a152`, and row 88 then let it keep
  `--slab-fill-ahead` (`eb5db9b`). Row 84 still owes the
  `pipe_inst_reserve()` restoration in `--sym`'s VRAM check.)

---

## Summary Table

| STATUS row | Source & commits | Idea | Reported gain / value | Cards helped | Est. diff | Notes / interaction with current `main` |
|---|---|---|---|---|---|---|
| **77** | PR #13 (`d94c70fa`, `861d21f6`) | Warp meeting points (`__syncwarp`), converged `pl_reduce`, warp-ballot `k_build_summary_g` | −7% to −30% (AS276 `I17` biggest; `k_transform` ~−14%; summary ~−2 ms/slab) | **All GPUs** | ~90 lines | Byte-identical, zero new flags. Apply `__syncwarp` to both `PHASE=true` (`467a380`) and `PHASE=false` in `sieve_small`, plus `k_apply_sparse`, `k_fill_s0_dyn` (`COMPACT` `3dde6f1`), and `k_resieve_scatter*`. Recheck SASS `YIELD`/`BSSY`. |
| **78** | Greg (`a781231`) | `--fill-rows 4` at `logI 16` on wide GPUs (`>= 64` SMs) | **PORTED + GATED 2026-12-22**, no-op on this 48-SM card by design. Greg: **−9.1% wall** on RTX 4090, **−16.4% wall / −29.1% fill** on H200 | Wide GPUs (`>= 64` SMs: 4080/4090/5080/5090/A100/H100/H200) | ~120 lines | Byte-identical; keeps `0` on narrower cards like 48-SM RTX 5070 where it was neutral. Needs deferred `fill_rows_dependents()` so `--fill-merge` and option refusals wait for device query. |
| **79** | PR #13 (`861d21f6`) | Packed `uint4` small-sieve table (`spk`) | **DONE 2026-12-22: −5.90% AS276-I17, −2.15% AS276, −2.13% nfs, −0.98% snfs301** (PR #13 predicted −1% to −5.7%) | **All GPUs** | ~100 lines | Collapses 5 array loads to 1 `LDG.E.128` everywhere non-`PHASE` runs (side 0 dense/sparse, `I17`, `J > 32768`, warp/block/fold tiers). Can also pack `467a380`'s 3-array `PHASE` table (`meta, root, unit`) into 1 `uint4`. |
| **80** | Greg (`a8a8597`, `fe69c2e`, `170303e`, `673efa7`, `a5e27c9`) + PR #13 (`caeb63ba`) | Correctness, safety & Windows MSVC fixes bundle | Prevents broken Windows builds, silent `msieve -nc3` failures, and wrong-poly wasted runs | All platforms | ~380 lines | See Phase 0 details below. Zero GPU changes except low-B1 ECM (`170303e`). |
| **81** | Greg (`42d7a52`, `027c7fe`, `5ef3d4c`, `3dba293`, `d51f7a6`) | `--sym`: algebraic orbit reuse for symmetric SNFS polynomials | **~−25% wall** at orbit size 2, **~−37%** at orbit size 4 (T4/A100/H200) | **All GPUs** (symmetric SNFS on `--sq-side 1`) | ~2,000 lines | Reuses leader's entire side-1 prep + fill + apply across Klein-four orbits (`rho -> -rho`, `rho -> rho^-1`). Source-level grouping keeps checkpoints/resume exact; untouched on GNFS. |
| **82** | Greg (`e8480db`, `c053175`, `cdaac97`, `d292da4`, `ac176c7`, `5fe6e52`, `f2e9618`) | `--cof-async`: off-loop cofactor flush & checkpoint | **DONE & GATED 2026-12-30 (RTX 5070: −0.19% to −1.02% wall across 6/6 jobs, `0.0 ms` flush wait, 48/48 `[IDENT]`; Greg H200: −2.1% to −2.9%); hides slow-FS `fsync`** | **All GPUs** | ~450 lines | Default ON under `--pipeline --cofactor`; ~88 MB VRAM (0 MB pinned host RAM), persistent worker + non-blocking stream, silent non-latching OOM degrade after all sieve checks, 153/153 6-arch SASS identical, `abcheck` 43/43 + `qhcheck` 16/16 + `SIGINT`/`SIGKILL` + `memcheck` ×3 + `racecheck` PASS. |
| **83** | Greg (`101cbfc`, `6503b5d`, `4ef36e8`) vs PR #13 (`a63ed082`, `81cc11df`) | Small-L2 / cross-card scaling: startup slab calibration (`slabcal.cuh`) vs L2-aware fill passes | Greg: **−32%** on T4 (fixes 3%–61% loss on 8/12 GPUs); PR #13: **−15% to −18%** on RTX 3070 (4 MB L2) | Small-L2 / volunteer GPUs (Turing, Ampere, Pascal) | ~730–1,200 lines (Greg) / ~350 lines (PR #13) | Two competing/complementary approaches. Greg's startup calibration generalizes across arbitrary cards without L2 heuristics; PR #13's fill banding auto-disables at L2 `>= 16 MB` and is untested with `--fill-concurrent` / `--slab-fill-ahead`. |
| **84** | Greg (`120247f`, `9086940`, `2a06d1b`, `f2e9618`, `3ddc9bd`, `6304e80`, `08da982`) | `--instances`: N concurrent pipelines on one GPU | Fills big GPUs on small jobs (untimed on latest base) | Wide GPUs on small jobs | ~1,600+ lines | Largest footprint; lower priority until rows 77–83 settle. |

---

## Phased Execution Plan

### Phase 0 — Correctness, safety & Windows fixes (STATUS row 80; can do without GPU)

1. **Windows MSVC option-chain split (`greg` `a8a8597`, +20/-4 lines in `bench/bench_main.cu`)**
   - `bench/bench_main.cu` currently has **141** `else if (!strcmp` links across only 2 chains; `cl.exe` fatal-errors (`C1061: blocks nested too deeply`) around ~80 links per chain. Split into 3 chains (~45 links each) with `else parsed = 0; if (parsed) continue;`.
2. **Negative leading algebraic coefficient fix (`PR #13` `caeb63ba`)**
   - `msieve -nc3` silently exits 0 with `"cannot handle negative leading algebraic polynomial coefficient"` when CADO produces `c_deg < 0`.
   - Negate `A0..Ad` as strings when `c_deg < 0` (leaving `R0`/`R1` and relations untouched) in **both** `job_to_msieve.sh` **and** `bench/autoparam.c`'s `msieve.fb` writer (~line 1739), plus a note in `RUNBOOK.md`.
3. **Common-root validation `F(-Y0, Y1) ≡ 0 (mod n)` (`greg` `fe69c2e`, ~200 lines in `bench/poly.c`, `bench/fbtest.c`, `bench/bench_main.cu`)**
   - Refuses mismatched polynomials or wrong `n:` before wasting a run (occurred in production on NFS@Home). Reconcile cleanly with `poly_t::ns[1024]` already added by `--auto` (`1c1a229`).
4. **ECM stage 1/2 low-B1 fold (`greg` `170303e`, ~118/-53 lines in `bench/cofac.cuh`, `bench/bench_main.cu`)**
   - Folds primes in `(B1, D/2]` into PRAC stage 1 when `B1 < 30` instead of refusing or silently disabling stage 2, and keys the stage-2 watchdog on `B2` rather than giant-step count.
5. **Minor tuning/logging cleanups (`greg` `673efa7`, `a5e27c9`, `5fe6e52`)**
   - `tunecheck.sh`: clear `FAKE_*` env vars between scenarios.
   - `tune.sh`: ensure `CUDA_VISIBLE_DEVICES` handling is synced (verify against `bf35c54` / row 72 first).
   - `cofac`: announce mixed-width once per process instead of per queue.
6. **Follow-up note from PR #11 (`bench/rfb.c:23`)**
   - `rfb.c` still hardcodes `#define MAXLIMB 8` (256 bits) for `Y0`/`Y1`, while `poly_t` now scales with `BN_DEC_MAX` (up to 512 bits) and `fbgen.c`/`fbgen_gpu.cu` allow 20 limbs. Optional small bump to `BN_LIMBS` (or 16) if large-base SNFS jobs like `15^97` (361-bit `Y0`) are needed.

### Phase 1 — High-ROI, card-agnostic kernel wins (STATUS rows 77, 78, 79)

1. **Row 77 (PR #13 kernel convergence & coalescing):**
   - `bench/plattice.cuh`: refactor `pl_reduce()` to record `top` and execute the final half-step once outside the loop. Verify bit-for-bit on CPU with `fbtest` (45.7M cases) and `xftest`.
   - `bench/bench_kernels.cu`:
     - `sieve_small` thread tier: warp-uniform loop `eb = nwrp + (tid & ~31u)` + `__syncwarp()` for **both** `PHASE=true` (`467a380`) and `PHASE=false`. Verify SASS `YIELD`/`BSSY` and register counts across `sm_75..sm_120`.
     - `k_apply_sparse` thread tier: replace `if (e >= nsmall) continue;` with `if (e < nsmall) { ... } __syncwarp();`.
     - `k_fill_s0_dyn`: replace early `continue`s inside the `w` loop with `if`/`else` + `__syncwarp()` (compatible with `COMPACT` walks from `3dde6f1`).
     - `k_build_summary_g`: 1 warp per output word + `__ballot_sync(0xFFFFFFFFu, o != 0u)` when `!(blockDim.x & 31u)`.
   - `bench/td.cuh`: warp-uniform trip count + `__syncwarp()` in `k_resieve_scatter` and `k_resieve_scatter_coarse`.
   - **Gate:** CPU `fbtest`/`slabtest` + multi-arch `-Xptxas -v` / SASS diff before GPU A/B; then 4-round interleaved A/B on `c135`, `c183`, `c194`, `de222b73`, `snfs301`, `AS276`, byte-identical.
2. **Row 78 (Greg `logI 16` `--fill-rows 4` on `>= 64` SMs): PORTED + GATED 2026-12-22, uncommitted.**
   - Ported `FILL_ROWS_CARD` / `FILL_ROWS_I16_MIN_SMS` (64) and `fill_rows_dependents()` from `a781231`. The cherry-pick CONFLICTS: `607cedb` factored out `select_and_init_cuda_device`, so the hunks were applied by hand.
   - **An extra hunk `a781231` does not contain.** Our `auto_probe_candidate` has its own copy of the `logI <= 15 ? 4 : 0` rule. Ported blind, `--auto` would calibrate its `logI 16` candidates against a row tier the real run switches ON — a calibration measuring a configuration that never executes, on exactly the wide cards this row is for. That path already holds `prop`, so it resolves there and no sentinel ever enters `pcfg`. **Anyone merging this the easy way gets the main path and keeps the stale `--auto` rule.**
   - **Gated:** `work/port-r78/gate_r78.sh`, 13 checks, 0 failures; `abcheck` 36/36 vs `d280c9f`, `fillcheck` all arms byte-identical, `make check` 0.
   - **The 48-SM card cannot reach the win.** The gate carries a second binary built `-DFILL_ROWS_I16_MIN_SMS=32` to run the wide-card branches locally. Note `fillcheck` alone could NOT have caught a tier defect at `logI 16` here: on the production build the tier is off at 48 SMs, so its "all arms byte-identical" says nothing about the arm that runs on Greg's fleet. The explicit `--fill-rows 4` identity arm is what covers it.
   - **Mutation:** reverting the `--auto` probe rule is caught; removing the `!= FILL_ROWS_CARD` guard is caught. The guard matters more than `a781231` claims: its message names `--logI 16 --fill-concurrent`, but the real symptom is that EVERY default `logI 16` run below the threshold is refused.
   - **Threshold raised 64 → 100 (2026-12-22, Kyle's call).** Greg's 48-SM anchor — finding 107's "neutral to +1-3% fill" at c194 I16 — **no longer reproduces**: replayed against current HEAD it is **+17.30% wall / +165.77% fill**, while the same replay at logI 15 gives **−5.24%** against finding 107's recorded −5.5%. One half reproducing and the other not is what makes this a finding rather than a broken harness. The interval is therefore [+17%, −9%] across 48..128 SMs, not [−1%, −9%], crossing zero near 100.
   - **100 is not better measured than 64 was** — what changed is which way the error hurts. Too low costs ~a fifth of throughput (64 would have switched on a 76-SM 4080 or an 84-SM 5080); too high only forfeits a gain.
   - **The wide-card anchors are also unreplayed.** The 4090 and H200 numbers are from 2026-12-01, before row 79 and `6fa56f8`/`607cedb`. If two months of fill work invalidated the narrow anchor, they may have moved too — in which case 100 moves again. **Tell Greg:** his threshold's lower anchor is stale, and the `--auto` hunk below is missing from `a781231`.
   - **Still owed:** the win itself on a wide card, and a mid-width datapoint. Next up is a 5080 (84 SMs) on Vast — it sits between the old threshold and the new one, so either answer is informative. `tune.sh`'s header carries the ready `-a "R0=--fill-rows,0 R4=--fill-rows,4 R8=--fill-rows,8"` recipe; it is deliberately not in the default grid, because three extra arms lengthen every tune on every card and `tunecheck`'s `-t` budgets are calibrated to the grid's size (adding them failed 6 of its checks).
3. **Row 79 (PR #13 packed `uint4` small-sieve table `spk`): DONE 2026-12-22, uncommitted.**
   - Ported `ss_pack` / `spk` (`{m, rt, magic, min(g, 0xFFFFFF) | (lp << 24)}`) **and** `PHASE=true`'s `{meta, root, unit, 0}`, so both paths issue a single `LDG.E.128`. Four read sites converted, not PR #13's one (see STATUS row 79).
   - **Measured:** AS276-I17 **−5.90%** wall (6/6 rounds, [−6.19..−5.70%]), AS276 −2.15%, nfs −2.13%, snfs301 −0.98%, c183 −0.68%, AS1560 −0.48%. Byte-identical in **72 of 72** runs; `abcheck` 36/36.
   - **Gated:** `work/port-r79/gate_r79.sh` — `abcheck`, `fillcheck`, `tunedgate` (48/48), `qhcheck`, `cofcheck`, `make check`, and `compute-sanitizer` memcheck over **both** packings plus racecheck, all clean. Host proof `work/port-r79/packproof.cpp`: 513,500 cases, 0 bad, with 4 mutants all caught.
   - **Trap found, worth remembering:** `slabtest.cpp` compiles `td.cuh` with the **host C++ compiler**, where `uint4` does not exist, so the block needs `#ifdef __CUDACC__`. `make all` does not build `slabtest.o` but `make check` does — an identity-only view of this change would have shipped a tree that does not build.
   - **Still open (deliberately not folded in):** the five original arrays are still uploaded alongside `spk`. Two are genuinely still read on the device — `sp` for `k_apply_sparse`'s binary search over moduli, which wants the 4-byte stride, and `slp` at several non-`ss_setup` sites — so "drop them all" is not available as stated; trimming the dead ones is a separate measurable change.

### Phase 2 — Larger pipeline & algorithmic wins (STATUS rows 81, 82, 83, 84)

Evaluate in order after Phase 1 lands:
1. ~~**Row 81 (`--sym`)**~~ — **DONE 2026-12-31 (`696a152`), and measured at -23.2% on `2_2742L` once row 88 (`eb5db9b`) let it keep `--slab-fill-ahead`.** Greg's `sym.c`, the orbit grouping in `fbgen.c`, `symcheck` and the `pipeline.cuh` integration are all in. Left over: row 84 owes `pipe_inst_reserve()` in `--sym`'s VRAM check, and the across-q ahead fill is still off under `--sym` (remainder of row 88).
2. **Row 82 (`--cof-async`):** Clean −2% to −3% wall win across large jobs and hides slow-filesystem checkpoint `fsync` stalls. Port `e8480db` + follow-ups (`c053175`, `cdaac97`, `d292da4`, `ac176c7`).
3. **Row 83 (Small-L2 / cross-card scaling):** Prefer Greg's startup slab calibration (`101cbfc` `slabcal.cuh` + `6503b5d` `vram_model.h`) as the general cross-card mechanism; if we later want extra headroom on 4–6 MB L2 Ampere cards, benchmark PR #13's `--fill-passes` / `--fill-gate-passes` (`a63ed082`, `81cc11df`) head-to-head against slab calibration.
4. **Row 84 (`--instances`):** Defer unless small-job utilization on wide GPUs becomes a bottleneck.

---

## Ideas Reviewed & Explicitly Skipped (Already Refuted or Superseded)

- **Greg `CF_LMIN=2` (64-bit PTX cofactor arithmetic, `974768a` + `3c1a831`):** Tested on Kyle's base — correct, yield-neutral, and **slower**. Do not build.
- **PR #13 `--rec-bytes 2` / `--no-resieve-scan` (`ccc90780`):** Opt-in VRAM reducers that slow small jobs by 12–25%; partially superseded by `3dde6f1`'s −20% VRAM compact walks with positive speedup.
- **PR #13 `--q-shape-skip` / `--q-shape-passes` (`f2183ba3`, `4f93490c`):** Changes the relation set and adds complex multi-pass orchestration (`passes.cuh` re-entering `bench_main_impl`) for modest −1% to −7% time-to-target on smaller jobs (and note STATUS row 51 already measured shape-based cuts as small). Defer unless revisited for small-job time-to-matrix.
- **PR #13 `gpunfs.py`, `bench/optbench/`, `bench/polysel/`, and PR #14 (`research/polysel/`):** Overlaps with native `--auto` (`1c1a229`) and carries ~600+ raw data/log files. Useful reference only (PR #14's finding that Murphy E is within ~1.5% of best measured `sec/urel` at c110 is a handy data point).
- **PR #13's own refuted leads (recorded there):** sort-based bucket fill (+19–27% slower), one-sided sieving with batch smoothness, tensor cores (ceiling 1.01–1.05×), skip threshold 3.
