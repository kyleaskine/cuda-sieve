# STATUS — what exists now

`RESULTS.md` and `../prototype.md` are lab notebooks: they record findings in
the order they were discovered, including the ones later refuted, because the
refutations are the most useful part. That makes them bad at answering "what
does this thing do today". This file answers only that, and holds nothing that
is not current. **Last updated 2026-12-22 (row 77 refuted on this card and reverted to a patch; row 80 partly done, reviewed, 10 findings fixed, in the tree).**

**Pruned 2026-11-10.** Closed items are cut to their outcome, their finding and
whatever they left open; superseded measurements are gone, and the finding in
`RESULTS.md` has the rest. The text as it stood before the prune is
`git show eaba635:bench/STATUS.md` (and before the 2026-10-29 prune,
`git show cadcf3c:bench/STATUS.md`).

## Architecture

One process, both sides, **two units of work in flight** (a slab, or a whole
special-q on one-slab plans):

```
per special-q (per slab where the plan has several):
  host    reduce the q-lattice, build the three modulus tiers
  device  k_transform    plattice transform of the factor base
          k_fill_rows    bucketed q < 4I at logI <= 15: row-banded, one
                         atomic per region per row for a warp's hits
          k_fill_atomic  the rest: bucket-sieve into regions (no record where
                         gcd(i,j) is visibly > 1: both even, or 3 | both, and
                         5 or 7 | both with several slabs per q; side 0 stores
                         only under side 1's survivors)
          k_fill_s0_dyn  slabbed gated side-0 fill: confined 1-wave dynamic
                         warp work-stealing (leaves room for stream-0 TD),
                         optional interleaved uint2 {rec, fbi} output
          k_fill_merged  one slab per q: the two above as one launch, the
                         row tier to q < 8I
          k_apply        norm init + small-prime line sieve + bucket add
                         + threshold scan  ->  survivor bitmap
                         (both-even cells get no norm and no small-prime hits;
                         side 0 computes the norm only under side 1's
                         survivors, --norm-gate, and runs row-wide sparse over
                         those survivors with dense overflow fallback,
                         --sparse-apply)
  (side 1 first, then side 0)
  device  k_intersect_compact   both-sides bitmap AND, gcd filter, rank scan
          trial division, classification, resieve
                               (resieve of q < 4I row-banded at logI <= 13;
                               side 0 resieves from its gated bucket records,
                               --resieve-scan)
                               (the candidate RECORDING pass is
                               k_td_record_warp, one warp per candidate;
                               the dense small-prime pass is decoupled
                               k_td_scan_* + k_td_norm_and_div over a
                               Granlund-Montgomery fast table)
          k_cof_enqueue  into a cross-q device queue; at each flush, k_cofac
                         (ECM on both sides) splits the queue
  host    emit relations (on a writer thread)
```

**Two units in flight (findings 108-109, 121, 123, 136; `--q-pipeline`).** Once
a slab's intersection is done, the next slab -- or, after a q's last slab, the
next q -- is prepared and both its sides are sieved on a non-blocking stream,
while this slab's trial division and cofactorisation run on the legacy stream.
On one-slab plans, fill ahead (`--fill-ahead`) also runs the q after next's
side-1 fill during this q's TD, `--q-prep auto` prepares the next q during
this q's TD when its sieve has already finished, and `--td-ahead` queues TD's
record pass ahead of its count readback. Only `plat` and `rowrt` are doubled,
plus a third walk-cursor buffer on slabbed plans; the bucket array is not.
When that extra does not fit in free VRAM the run stays single-queued, and the
banner and run log say so (`# q-pipeline` line). `--fill-concurrent` and
`--qspan` exclude it; `--no-q-pipeline` turns it off. Per-stage times then
include sharing the card: only wall clock per q is additive, and `unaccounted`
and acc/wall are reported as n/a; use a `--no-q-pipeline` band to diagnose
host starvation.

**The two sides share one bucket allocation and run in turn**, side 1 first.
Side 0's fill stores records only where side 1's survivor bitmap (folded to
4 positions per bit at `logI <= 16` on cards with >= 48 MB L2 when the slab's
shift-2 gate fits within `L2 / 3` via `--fill-gate-shift 2`, or 8 positions
per bit via `--fill-gate-shift 3` elsewhere; finding 179) has a survivor
(`--fill-gate`), on slabbed plans via `k_fill_s0_dyn` (`--fill-s0-dyn`, default
on, with optional interleaved `uint2 {rec, fbi}` output into `2x` `d_ridx` when
free VRAM fits with `2 * PIPE_VRAM_MARGIN` after reserving `--slab-fill-ahead`
+ 16 MiB slack), and side 0's apply computes the log norm only at side 1's
survivors
(`--norm-gate`, on wherever the fill gate is, finding 141) and, on `sm_86`
(Ampere), `sm_89` (Ada), and `sm_120` (Blackwell) by default or opt-in via
`--sparse-apply` elsewhere, compacts those survivors row-wide in shared memory
with dense overflow fallback (`--sparse-apply`, finding 164; ported & gated
2026-11-27).
`--fill-concurrent` is an opt-in two-stream path with a second bucket
allocation (finding 94); it overlaps the sides of one q, so it turns these
gates off, and it excludes `--q-pipeline`.

**Defaults, all output-identical** (each has a `--no-` form or a level that
restores the old path, and the run log names what a run got):

- **Sieve skip** (finding 100, `--sieve-skip 2`): both-even positions are
  never sieved, `3 | i, 3 | j` is skipped in fill, and (finding 150) 5 or 7
  dividing both on plans of several slabs per q (`--fill-skip57`).
- **Fill** (findings 107, 132, 150): the row tier (`--fill-rows 4` at
  logI <= 15, `--resieve-rows` at logI <= 13), the side-0 fill gate,
  bucket regions sized by row class (`--row-cap`), one launch for both
  tiers on one-slab plans (`--fill-merge`, row cut 8, 128-thread blocks),
  and 4608 x 32 fill blocks elsewhere (`--fill-blocks`). `bench/fillcheck.sh`
  is the identity gate.
- **Small-prime sieve** (findings 101-102, 129, 131, 145-146): the block and
  warp tiers share their per-entry setup; powers of two <= 32 are folded
  (`--tiny-fold`) and 3, 5, 7, 9 come from tables (`--tiny-table`); moduli
  below 36 are walked by the whole block and below 256 by one warp each
  (`--ss-block-cut`, `--ss-warp-cut`, runtime flags since finding 146).
- **Bucket records carry log p** (finding 130); slices start only where the
  log changes (finding 128).
- **Cofactorisation**: ECM on both sides with an effort ladder by `lpb`
  (finding 125), a per-side plan and the 3LP abort rule (finding 126); see
  "Cofactorisation" below.
- **Output** (findings 137, 138, 142): relations are formatted by hand and
  written by a writer thread; the in-loop checkpoint waits at least 30 s.

**Approximate default (`--pipeline` only):** side 1's apply uses guarded
128-cell quadratic log-norm interpolation (`--norm interp`, finding 167;
default under `--pipeline` when the launch shape fits, falling back to exact
Horner on unsupported shapes; `--norm horner` restores exact Horner and stays
the standalone harness default). Measured 99.976–99.987% cell-exact
(`max |d| = 1`), 0 lost / 0 gained across >235K relations on 7 jobs and
3 architectures, and 7/7 `abcheck.sh` `cof`/`stop` cases (497,913 relations)
byte-identical to exact Horner.

`bench/tune.sh` (finding 146) times the speed-only knobs (the tier cutoffs,
`--fill-blocks`, `--fill-gate-shift`, `--fill-merge`, `--slab-fill-ahead` and
its grid) for one job on one card, interleaved and rotated on the same q,
relations compared, and adopts a value only if it is slower in no round and
faster by more than 1% and by more than the defaults' spread. Ladders step
past the grid's edges, stage 2 times every other knob on top of the best,
and the confirmed winner is saved per card and logI to
`~/.config/cuda-sieve/tuned.txt`, which every `--pipeline` run on that
machine applies (RUNBOOK, "tune.sh saves what wins"). The defaults above
were chosen on the 5070 (sm_120). Since finding 162, pipeline runs on sm_89
take a warp cut of 1024, on sm_86 and sm_89 at logI 16 a fill grid of 589824,
on every sm_120 card the ahead fill, and (finding 179) at logI <= 16 on cards
with >= 48 MB L2 (when slab gate <= L2/3) `--fill-gate-shift 2`
(`tuned_card_defaults`); row 44 has what each card wanted.

**The algebraic factor base is generated in-process by default, added
2026-08-24.** With `--fb1` omitted the pipeline calls the same GPU root finder
that backs the standalone `fbgen_gpu`, so a run no longer needs a
multi-gigabyte roots file staged first — which is what lets a BOINC work unit
carry only the job. `FBGEN_GPU.md` is the reference and `fbgpucheck.sh` gates it
across degrees; `--fb1`/`--cadofb` still take a file when one is wanted.

`--relations NAME` stages to `NAME.part` and renames to `NAME` only when the
band completes. The `.part` is the **durable artifact**, not scratch: at most
every 30 s, at a flush boundary under `--cofactor`, it is fsynced and
`NAME.part.ckpt` records the next `(q, rho)`, the byte offset, the relation
count, the derived scale/allowance and a job fingerprint. Rerunning the same
command resumes there; `--restart` discards; SIGINT/SIGTERM and `--stop-file`
stop cleanly at the next special-q; `NAME.lock` refuses a second writer. A
stopped and resumed band reproduces the uninterrupted one byte for byte,
`kill -9` and a torn final line included, and the install gates re-check
that on c135 (kill -9 at 20 s and 45 s, and each clean stop). See item 12a.

`--log PATH` appends a run log: a header block naming the commit, argv, job
fingerprint, card, geometry and factor-base convention, then a timestamped
record every `--log-every` seconds (300 by default) carrying progress
alongside `GPU-accounted / wall`, GPU utilisation, board watts and host load.
Item 12b.

### Distributed packaging (BOINC), added 2026-08-15/16

Optional and compiled only under `HAVE_BOINC=1`; the ordinary build has no
BOINC dependency and its wrappers are no-ops. The app initialises and finishes
through the BOINC API, resolves every named input and output through
`boinc_resolve_filename_s()`, requests normal host-thread priority for the
feeder thread, and reports a nondecreasing fraction done at special-q
boundaries. `README.md` is the reference for building and for the workunit
command line.

**Which GPU a task runs on** is read from `init_data.xml`
(`<gpu_device_num>`, via `boinc_get_init_data()`) and **outranks `--device`**,
which is the opposite of this codebase's usual precedence and deliberate: a
`--device` in an app version or workunit template is shared by every task on
every host, so honouring it reinstates the all-tasks-on-card-0 bug the
assignment exists to prevent. `--device` selects only when there is no
assignment. Each task's stderr records which of the two happened, the device
count this process can see, and the card actually used. Startup also refuses an
ordinal past `cudaGetDeviceCount()` with both numbers named, rather than
letting it surface as a bare "invalid device ordinal".

**Reviewed and deployed 2026-08-17**: Greg Childers — who reported the
original all-tasks-on-device-0 failure — signed off on the assignment change,
and a BOINC queue is running with it. That closes item 13 as far as the
application is concerned. There are no checkpoint files in the BOINC sense:
a BOINC client quits a GPU task whenever it suspends it, and the restarted
task resumes from 12a's last checkpoint (the repo's own sidecar, not BOINC's),
so each suspend loses up to ~30 s at c135 (Known defects). Under a BOINC
client, unusable staging or checkpoint artifacts are discarded and recomputed,
up to three times per work unit; standalone runs still refuse them.

**Native Windows is now a supported build target.** `platform.c` carries the
filesystem/process/stop-hook differences, `build_windows.bat` builds a static-CRT
`bench.exe`, and the Windows binary includes the same in-process GPU algebraic
factor-base generator used on Linux. `build_windows.bat fbgen_gpu` additionally
builds the standalone reusable-roots-file generator. Cross-platform relation
bytes are gated separately by `wintest.bat`; Windows process termination still
has the documented limitation that `TerminateProcess` cannot run a checkpoint
handler, so use `--stop-file` for a clean stop.

## Current size limits and j-slabbing

The production pipeline supports rectangles larger than `2^31` positions by
**j-slabbing** them (since 2026-08-24). There is no unsafe override of the
local arithmetic bounds.

| quantity | current limit | immediate reason |
|---|---:|---|
| local sieve slab | `2^31` positions | bucket/bitmap/rank positions remain `uint32_t` |
| full pipeline rectangle | no total-area cap under `--pipeline`; `logI` in [2,20] | host scheduler splits `J` into safe slabs. Outside `--pipeline` the old `I*J <= 2^31` refusal still stands (`bench_main.cu`, the `!cfg.pipeline` check) |
| `lpb` | 64 | a resulting prime is stored in one `uint64_t` (was 32 until 2026-08-17) |
| `mfb` | 127 | the cofactor queue narrows residuals to `mz<4>`, whose even/odd product needs them below 2^127 (128 until 2026-11-09); 96 in a `CF_LMAX=3` build |
| large primes per side | 3 | `ceil(mfb/lpb) <= 3` is checked before the run |
| exact norm | 384 bits (`BN_LIMBS` 12) | build-time knob, even limbs 4..16; a lattice needing more is SKIPPED with a warning, never wrapped (was 256 until 2026-08-27) |

**Slab planning.** Automatic planning targets **32,768 bucket regions per
slab** (`SLAB_PERF_REGIONS`), which at the default `--region 14` is `2^29`
positions, and splits only an area of at least twice the target (deliberate
hysteresis; `slab.h` and `slabtest` pin both). With default `J=2^(logI-1)` and
`bkthresh=I`, I15 uses 1 slab, I16 4, I17 16, I18 64, I19 256, and I20 1024.
`--slab-j N` overrides it; the `2^31` position bound stays mandatory. Raising
`bkthresh` can still make the planner choose smaller slabs. What the target
rests on, all on the 5070 at c194 I16:

- **Fill is minimised at a fixed region count, not a fixed area** (findings
  79-80): `fill = L(nregion) + 1.178 x nslab`, `L` least at 16,384 regions
  and 32,768 the reachable optimum at region 14. Region 14 is the joint
  optimum because `k_apply` launches one block per region and costs +52% at
  region 13, +157% at region 12. **The card-dependent quantity is
  `nregion`, not slab size.**
- **`L(nregion)` is DRAM traffic** (finding 81): past the knee, bucket lines
  are evicted before eight 4-byte appends fill a 32-byte sector, so the
  memory system read-modify-writes them (DRAM reads +135% at flat L2 reads).
  That is associativity/sector-bound, not capacity-bound, which is why a 6 MB
  3090 and a 48 MB 5070 agree.
- **The sweep** (finding 78, total area `2^31`, slab count the only variable):
  complete ms/q 439.6 / 386.3 / **355.7** / 361.1 / 396.3 / 460.3 / 611.1 at
  1 / 2 / **4** / 8 / 16 / 32 / 64 slabs. Each slab streams ~42 B per
  factor-base entry (929 MB at c194), 1.18 ms per slab of fill; below `2^29`
  the dense TD pass grows too (item 18). At area `2^32` the optimum stayed at
  `2^29` per slab (8 slabs), so slab size is what controls it.
- **Open:** an L40 preferred `2^30` slabs (65,536 regions) at area `2^32`
  (finding 72), 4.6% faster; capacity was never the reason, so that needs its
  own explanation, on a matched job.

### Why the lattice walk itself is wide

A local sieve position still fits in 31 bits, but the Franke-Kleinjung reduced
**increment** need not fit in 32. For realistic factor-base primes,
`(j0 << logI) - mi0` or `(j1 << logI) + i1` can exceed `2^32` even on I15/I16.
The earlier `uint32_t plat_t` therefore had a latent wrap: it could create
spurious sieve hits even before whole-area slabbing was needed. `plat_t` now
stores 64-bit increments; the bounded local walk terminates instead of wrapping
when its exact next hit leaves the 32-bit coordinate, and slab continuation is
carried exactly in 64 bits between slab origins.

**The walk POSITION is now 64-bit too, in every wide fill and resieve
kernel (`k_fill_l1` excepted, see below), and
that is a speed decision rather than a correctness one (finding 73).** The
32-bit form (`pl_next`) reaches its bound by saturating, which costs a branch
per increment; `pl_next64` is a plain wide add. Measured idle at −6.1% of fill
on an unslabbed geometry; converting the slabbed walk the other way — down to
32-bit — cost +6.0% on a contended card and was not repeated. Positions
themselves still fit in 31 bits, so records, bucket indices and bitmap offsets
remain 32-bit; only the walk variable is wide. **Row 73 (finding 188) adds an
exact 8-byte `plat_c_t` + 4-byte continuation cursor encoding for whole
rectangles `I * J <= 2^31`:** `pl_make` still computes the full 64-bit
increments, but increments `>= 2^31` are tagged with `0x80000000 | (inc &
(I - 1))` so the strip thresholds still decode identically while any terminal
advance clips once outside the loop to `2^31` (keeping `x + step <= UINT32_MAX`
branch-free and `>= xmax` through the final slab). Larger rectangles
(`I * J > 2^31`, e.g. I17 or `J = 65536` at I16) and standalone harness paths
continue to use wide 24-byte `plat_t` and 64-bit cursors. **`k_fill_l1` is the exception
and keeps `pl_next`**: `__launch_bounds__(512, 3)` caps it at 40 registers, it
fits in exactly 40 today, and widening its walk made ptxas spill (12 B stores /
8 B loads) rather than lower occupancy — the only spill in the build. So the
32-bit walk is still a shipping device path and `verify_walk_slabs` still gates
a real kernel.

This widening costs 8 additional bytes per uploaded full-FB entry. Slabbed
runs additionally keep two 64-bit continuation values per entry (16 bytes per
entry total); unslabbed runs allocate no continuation arrays.

### Larger rectangles: memory is now the main constraint

The bucket array and survivor bitmaps are allocated for **one slab** and reused,
so a full I17/I18/... rectangle no longer requires a monolithic `2^33`/`2^35`
position workspace. Area-proportional work still scales with the full rectangle,
and every slab streams the whole factor base again -- 929 MB at c194 I16,
measured, finding 78 -- so the number of slabs remains a runtime consideration
even though it no longer multiplies peak bucket memory.

The measured pre-slabbing memory model for the two large allocations remains a
useful per-local-area reference:

| local area | bucket array | three survivor bitmaps | subtotal |
|---:|---:|---:|---:|
| `2^31` | 5.53 GB | 0.81 GB | 6.34 GB |
| `2^32` | 11.06 GB | 1.61 GB | 12.67 GB |

For automatically planned full areas of `2^30` and above, `2^29` is now the
production performance target per slab. Larger local slabs remain available
through explicit `--slab-j` when they satisfy the safety limits. The `2^32` row
is retained as the old monolithic projection, not as an allocation the automatic
slabbed path makes.

### Exact-norm width — WIDENED 256 -> 384 BITS 2026-08-27

`bn_t` is the fixed-width magnitude that trial division builds the exact norm
in. It was 8 limbs, sized on a quintic: at q=120000053 the largest homogeneous
term was 224 bits, a 6-term sum stayed under 227, and 256 left ~28 spare.

**That headroom was a property of that polynomial, and a large octic blows it.**
On the Cunningham 2,1139+ SNFS form — **degree 8**, and provably so: 1139 =
17 x 67, so `x = 2^67 + 2^-67` leaves the minimal polynomial of `zeta_17 +
zeta_17^-1`, of degree `(17-1)/2 = 8`, with `Y1 = 2^67`, `Y0 = -(2^134 + 1)`
and `F(Y0, Y1) == 0 mod n` (checked 2026-09-01) — the exact algebraic norm runs **232-292
bits** depending on the q-lattice, and the tail is driven by the SHAPE of the
reduced basis rather than by the sieve area — **shrinking `logI`/`J` does not
escape it**, and neither does a tighter estimate, since `norm_exact_bound_bits`
sits only 2-3 bits above the true maximum term. Measured: a 2000-q band at 8
limbs died after 116 q needing 260.75 bits, having written **no relations**, and
could not resume past that q because the checkpoint names it. The same band at
12 limbs completed and all 4,015 relations rebuilt both norms exactly.

**Cost, A/B on AS276** (C208, deg 5, logI 15, three runs each): `k_td` 1.138 ->
1.593 ms (+40%) and `k_td_record_warp` 0.234 -> 0.284 ms (+21%) — **+0.45 ms on
a 90 ms special-q, inside the ±0.8 ms run-to-run spread**. Registers 58 -> 78
and 68 -> 80 with **no spill**; `k_apply`, `k_classify`, `k_cof_enqueue` and
`k_rel_pack` untouched; the divide-down does not scale with the width at all
because `td_divide_out` loops on `bn_top` and the added limbs are leading zeros.
Memory is the term the timing hides: `sizeof(bn_t)` 32 -> 48 B, allocated **per
survivor and per candidate**, so it scales with survivors/q — ~2 MB at AS276's
39,042, and re-measure rather than assume on a job with far more.

**The gate is byte-identity, not a benchmark.** Every value that fit the narrow
build is represented identically in the wide one, so a wider binary must
reproduce a narrower one exactly on any job the narrow one could run; 12 limbs
qualified on AS276 with the same relation-file md5 and the same survivor,
candidate and split/dead/stuck counts. `make BN_LIMBS=N` (even, 4..16) sets it,
with a stamp file so changing it forces the rebuild.

At runtime `pipe_side_prepare_q` checks each q against the built width and
**skips** the ones that do not fit, warning each time and ending the band at
`PIPE_SKIP_MAX`. That keeps a band alive across a rare bad lattice; it is damage
control, not an answer, because every skip is a lost special-q. The band still
drains and checkpoints when it ends that way, but since 2026-09-05 it exits
`BENCH_EXIT_UNSUPPORTED` (3) and names the width to rebuild at, rather than
reporting a completed work unit (item 3c).

#### `normscan` — decide the width before distributing work

The client cannot fix an overflow: the fix is a wider **rebuild**, and a work
unit of a few hundred q out of tens of millions cannot even see a ~1e-5 tail
coming. So the width has to be chosen once, centrally, at planning time.
`normscan` (CPU only, built from the siever's own `sqgen_next`, `qlat_build`,
`norm_setup` and `norm_exact_bound_bits`) surveys a whole projected band for a
given poly and geometry.

**The sample maximum is the wrong statistic and the tool does not report it.**
On the 2,1139+ over 60M-460M at logI 15, 2,500 sampled (q,rho) gave a maximum of
242 bits and the confident, wrong conclusion that 256 sufficed; 160,018 samples
found q=367699421 at **273.08 bits**, with its nearest exceedances at 258.9 and
258.4. A sample of n out of N sees the 1/n quantile, not the 1/N one. `normscan`
therefore reports a **projected band maximum from an exponential fit to the
upper tail** and warns on proximity, not only on crossing.

**Exercised on the motivating job 2026-09-01**, with the 2,1139+ octic's real
coefficients, band 60M-460M, special-q on the algebraic side, 160,000 samples:

| geometry | median | 99% | sample max | projected band max | verdict vs 384 |
|---|---:|---:|---:|---:|---|
| `logI 15, J 16384` | 235.1 | 253.1 | 304.70 | 326.5 | OK, 57.5 bits clear |
| `logI 16, J 16384` | 238.4 | 253.1 | 304.70 | 326.1 | OK, 57.9 bits clear |
| `logI 16, J 32768` | 243.1 | 261.1 | 312.70 | 334.5 | OK, 49.5 bits clear |

Exit codes behave as documented (2 against `--limit-bits` 256 and 320, 0 at the
build's 384), the refusal names the right rebuild (`make BN_LIMBS=12`), and the
fitted tail scale **5.96-5.99 bits reproduces the beta = 5.9** the margin rule
was calibrated on. Doubling `J` costs ~8 bits at the 99th percentile, which is
why the survey is per geometry.

Exit codes are verdicts: **0 pass, 2 will overflow, 3 too little margin, 1 the
survey could not run, 64 usage.** `testsieve.sh` runs it **per geometry** —
the answer moves with the geometry (250 bits at 15e, 257 at 16e on that job) —
records a non-zero verdict and repeats it in the summary, but does not abort the
sweep, since the yield numbers are what say whether this geometry is the one to
rebuild for.

### LPB and MFB are separate widths

`lpb` bounds an *individual resulting prime*. `mfb` bounds the *composite
residual sent to cofactorisation*. Raising one does not inherently require
raising the other:

- Raising `lpb` above 32 required a `uint64_t` representation for split
  primes, unsplit prime residuals, sorting, emission, primality checking, and
  relation reconstruction. It did **not** require four-limb rho/ECM at
  `mfb <= 96`. **Done 2026-08-17** — see "64-bit large primes" below.
- Raising `mfb` above 96 requires `mz<4>` arithmetic even when the actual
  maximum is only 101 bits. Rho, ECM, probable-prime testing, GCD, and exact
  division all pay the wider modular-arithmetic cost. **Built 2026-08-18** —
  see "Cofactorisation" below.

The useful dispatch is fixed-width kernels selected on the host, independently
for each side:

| side's `mfb` | cofactor type | status |
|---:|---|---|
| `<= 64` | `mz<2>` | **not built, and deliberately so** — see below |
| `<= 96` | `mz<3>` | built |
| `<= 127` | `mz<4>` | built 2026-08-18; 127 since finding 153 |

The underlying `mz<L>` arithmetic was already templated; what was hardcoded was
the production queue/storage and its launches at `mz<3>`. Runtime
variable-length loops inside a kernel are not the intended design: they would
lose compile-time unrolling and likely increase register pressure. The
criterion is the bit bound, not the label: a 2LP side with `mfb=65` still needs
three limbs.

The `mz<2>` tier is left out on purpose. `CF_LMIN` is 3, so a side with
`mfb <= 64` runs three limbs and pays for a limb it does not use. That is the
same trade the rational queue already made when it went from two limbs to
three: the stage nearly doubled (+83%) and wall clock moved +0.64%, because
that queue is ~1% of a special-q. Reinstating a narrow tier means a third
instantiation to keep in step for a fraction of a percent.

### 64-bit large primes — BUILT AND VERIFIED 2026-08-17

`lpb` up to 64 is supported. The widening was confined to values bounded by
`lpb` rather than by `lim`: the split primes and unsplit prime residuals in the
cofactor queue (`d_sp0/1`, `d_sm0/1`), `mz_split`'s output, the relation
emitter on both the inline and `--cofac` paths, and the reconstruction gate.
The trial-division lists stay 32-bit deliberately — those are factor-base
primes, bounded by `lim`, which is well under `2^32` even for a C208. The
cofactor arithmetic did not change at all: `mfb <= 96` is still `mz<3>`.

The gate needed its own 64-bit arithmetic, which is the part that was not a
retype: `bench_is_prime32` cannot test a 33-bit factor and `bn_divmod_u32_pre`
cannot divide one out, so `cf_is_prime64` (deterministic Miller-Rabin, the
seven bases valid below `2^64`) and `cf_bn_divmod_u64` (128-bit long division,
stepping in 64-bit limbs because a divisor above `2^32` overflows a 32-bit
quotient digit) were added host-side. Without them the gate would have skipped
exactly the factors the change introduces.

Verified three ways: the 1500-q c147 band is **byte-identical** to its
pre-change MD5, so nothing moved at `lpb <= 32`; the c183 golden q at `lpb 33`
emits 58 relations carrying 24 factors above `2^32`, all reconstructing; and
that same file is **refused** when re-read at `lpb 32`, so the bound is
load-bearing rather than decorative. All three are now cases in `cofcheck.sh`.
On a 400-q c147 band at `lpb 33`, 8,810 of 2,075,496 emitted factors exceed
`2^32`, the largest `0x1ffd77b3b`.

What this does **not** cover is `mfb > 96`, which is the four-limb change
under "Cofactorisation" below.

This makes `lpb=33` with `mfb=64/95` a materially smaller extension than
`lpb=35` with `mfb=64/101`: the former needed 64-bit factor outputs but retains
two- and three-limb cofactor kernels; the latter needs a four-limb kernel on
the 101-bit side. Both ratios still ask for at most three large primes, so
`CF_MAXFAC` is not the blocker.

### Cofactorisation

**Width, per side.** Each side's cofactors run in the narrowest instantiation
that holds its `mfb`: `mz<3>` up to 96 bits, `mz<4>` up to 127 (no `mz<2>`
tier, for the reason under "LPB and MFB" above). `lpb >= 33` is necessary but
not sufficient for a fourth limb: `mfb` decides. AS276 (`~/code/ggnfs-distributed/AS276.job`, the C208, `lpbr/mfbr`
33/64, `lpba/mfba` 35/101) resolves to 3 limbs on the rational side and 4 on
the algebraic with no flag.

Forcing the wide shape on a job that does not need it cost a widened queue
x1.72 and **+8.8% of wall on the c183, +8.2% on the C194** (finding 70, before
the PTX arithmetic), so the dynamic per-side selector is what ships; it costs
one host-side switch per flush. `--cof-limbs N` / `--cof-limbs0 N` force a side
**wider** than its `mfb` needs (to time one job at both widths); narrower is
refused. `make CF_LMAX=3` builds the 3-limb splitter alone: same 3-limb
kernels, about half the `.nv_fatbin` and the `ptxas` time, a packaging
option, not a speed one.

Where the width lives:

- `CF_LMAX` / `CF_LMIN` / `cf_limbs_for_mfb` in `bench.h` — the build's width
  range and the mfb → limbs rule. `CF_LMAX` defaults to 4.
- `cofq_t.d_c0/d_c1` are **raw limb arrays plus `L0`/`L1`**, not `mz<3> *`. The
  stride is a run-time choice and `mz<3>`/`mz<4>` are distinct types, so the
  array cannot carry one of them in its type. `cf_run_rounds_dyn` is the only
  place that casts back.
- `k_cof_enqueue` is templated on `<L0, L1>` (four cheap instantiations) and
  the standalone `--cofac` batch parses at `CF_LMAX` and narrows per side.
- `resolve_and_check_cofactor_config` is the one place that has seen both the
  `.job` file and the command line, and refuses an `mfb` above what the
  chosen width holds.

The width invariant is asserted rather than trusted. `cof_classify` rejects a
residual above `mfb` and `resolve_and_check_cofactor_config` refuses an `mfb`
the side's width cannot hold, so nothing can reach the queue too wide for its
side — and if it does, `k_cof_enqueue` marks it `CF_OVERFLOW`, counts it, and
`cofq_flush` stops the run. The failure mode being closed is a *silently
truncated* cofactor, which does not crash: it emits a relation that
reconstructs to the wrong norm. Both previous versions of this array (2 limbs,
then 3) had exactly that bug.

**The ceiling that binds first is not the width.** `CF_MAXFAC` caps a split at
3 large primes, so `mfb <= 3*lpb` regardless. Going past 127 bits means 4LP,
which is `CF_MAXFAC` and `mz_split`'s `sp + 2 > CF_MAXFAC` stack guard, not
another limb.

**Method: ECM on every side, the default since 2026-10-21** (finding 125), at 8
curves x 4 rounds, `B2 = 30 * B1`, and `B1` on a ladder by `lpb`, one step
higher for a 3LP side: 2LP 100 / 140 / 200 / 280 / 400 at lpb 29 / 30-31 /
32-33 / 34-35 / 36-37, 3LP 140 / 200 / 280 / 400 / 560, continuing the ladder
(unmeasured) at 38 and up to 1120, each side its own plan from its own lpb
(`cof_auto_b1`, `COF_AUTO_CURVES`; per side since finding 126). On a 3LP ECM
side, after round 2 only records that have split once are run again
(`--cof-abort`, default 2, finding 126: +0.7-4.9% relations per second on C183
to C208 and SNFS-301 for 0.09-0.24% of relations). Measured within 0.067% of
saturated yield at every lpb 29-36 on c135, c183 and I16. ECM beat rho at 2LP
by 1.2x (lpb 29) to 3.3x (lpb 35) once the PTX carry chains landed.
`--cof-rho` forces rho on both sides; cofcheck pins the automatic method and
the derived plan for a mixed and a 2LP-only shape. A record that exhausts its
budget or its curves returns `CF_INCOMPLETE` and is dropped silently, so an
under-provisioned schedule shows up as a yield hole, not as a cofactoriser
error (finding 69: AS276 lost 13.7% of GGNFS's relations to a rho budget
calibrated on `lpba 32`).

**The arithmetic.** The curves are Suyama's, projective `A24 = (an : ad)`,
sigma = `c0 * 1000 + cv + 6`, with `c0 = r + 1` in round `r` (so round 0 runs
sigmas 1006 and up). The ladder costs 12 products per bit (finding 154: x_dbl's
redundant one removed). Products are PTX carry chains (finding 125), and since
finding 153 `mz_mul<3>`/`<4>` use the even/odd carry-chain layout of Greg
Childers' gmp-ecm branch `gpu-stage1-dynamic`, reimplemented (that code is
GPLv3, this tree CC0): 95 -> 46 SASS instructions per product at 3 limbs, 158
-> 59 at 4, which is what needs the 4-limb modulus below 2^127. `mz_mul`
returns the canonical `a*b/R mod n` in `[0, n)`, so regrouping products cannot
change a result. Not adopted from that branch: its ladder (GMP-ECM's param 3,
a third of Suyama's expected torsion) and its dedicated square (more SASS than
`mz_mul(a, a)` at 3 and 4 limbs). `make mulcheck` (`multest`, needs a card)
checks both widths against a bit-serial reference on structured words; rerun
`work/eomul/mutants.py` against it after changing a chain.

**`k_cofac` carries `__launch_bounds__(256, 2)`** (finding 97): at 256 threads
per block, 128 registers per thread is exactly two blocks per SM, and where
the stage-2 kernel lands without the bound depends on the toolkit and the
target, not on the source alone (130 registers on CUDA 13.4, 150 on 13.2, 168
on 12.8 for sm_120). Every instantiation is at or under 128 registers (finding
154). **The 256 is a hard launch ceiling** (`COFAC_THREADS_MAX`,
bench.h): `cf_run_rounds` launches `k_cofac` at `min(--threads, 256)` and the
chunk floor uses the same width, so a wider `--threads` still applies to every
other kernel instead of failing at the first cofactor flush.

**Gates.** `cofcheck.sh`'s width block: a 3-limb and a 4-limb run of the same
job are byte-identical (rho and ECM iterate in the true domain whatever
`R = 2^(32L)` is, and `gcd(qR^k, n) = gcd(q, n)` for odd `n`, so widening a
side changes the cost and nothing else); `lpb 33 / mfb 99` derives 4/3 with
nobody choosing it and every relation reconstructs; the same shape with
`--cof-limbs 3` is refused. The genuine 4-limb population is AS276's, checked
against the 1.5B-relation GGNFS corpus for that job (finding 69): over 30
special-q and an identical sub-rectangle, recall 3,044 / 3,045 = 99.97%, and
the 64 relations of ours that exist nowhere in their corpus all reconstruct.

### Performance accounting

**bench reads CLOCK_MONOTONIC_RAW (finding 134).** The WSL guest's
CLOCK_MONOTONIC is steered between nominal and 6.6-8.3% fast every few
seconds, so wall figures taken on this host before finding 134 read ~5% long
and carry up to ~8% of clock noise per run; RAW matches the card's timer to 1
part in 10,000. Two time sources are active (`systemd-timesyncd` and
`hv_utils`); which one steers is not identified, and choosing between them is
Kyle's call. **The wall clock (CLOCK_REALTIME) is stepped back instead**: about
2.48 s every ~32 s, measured 2026-11-11 at load ~18 (`work/twin/mtime/`).
`/usr/bin/time`'s elapsed and file mtimes use it. So a process time comes out
~2.5 s short when a step lands inside the run (finding 155's process-time
column), and `make -q` can find an object newer than the link that used it.
Time processes in-process on RAW, or over enough runs to average the steps.
**Cause, 2026-11-11 (`work/twin/mtime/fight.txt`):**
- The Windows clock is 4.07 s fast against NTP (`w32tm /stripchart`). The
  Windows Time service is stopped, with Manual start.
- WSL's host-time sync slews the guest towards Windows' time with the kernel
  tick at 10833 (+8.3%).
- `systemd-timesyncd` steers the guest to `ntp.ubuntu.com` and steps it back
  ~2.5 s at every 32 s poll.

The two never agreed.

**Fixed 2026-11-11 ~07:52 by Kyle.** The Windows Time service now runs with
Automatic start (time.windows.com, 1024 s poll), and `systemd-timesyncd` is
disabled in the guest, so the guest follows Windows alone. Afterwards:
- Windows is within 16 ms of NTP;
- the tick is 10000 in every sample;
- there are 0 wall-clock steps in 300 s;
- CLOCK_MONOTONIC / RAW is 1.00000 (`work/twin/mtime/*.after.txt`).

Timings taken before then carry the caveats above. Bench keeps reading RAW.

**Where the time goes** (finding 182, `nsys` + `ncu`, installed `3f4892a3`, commit `8bba396`, RTX 5070, `--no-tuned`, 2026-12-03, host load 5.7–7.7; replaces finding 169's Nov 28 table after Rows 50p2 and 60–66). Share of summed kernel time (`ms/q` in parentheses; I16 steady-state GPU idle is 0.25–0.42%, concurrency 1.94–2.02×):

| kernel | `c135` (`2.41`) | `c183` (`14.29`) | `de222` (`49.22`) | `c194` (`84.21`) | `nfs` (`82.96`) | `snfs301` (`85.55`) | `AS276` (`86.35`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k_fill_atomic` (s1 ahead `g614`) | — | — | **31.4%** (29.9) | **34.5%** (57.1) | **35.9%** (58.8) | **33.8%** (58.2) | **35.0%** (58.7) |
| `k_fill_merged` (both sides) | **42.2%** (1.25) | **37.7%** (6.90) | — | — | — | — | — |
| `k_apply` (s1 `NORM_INTERP`) | 16.2% (0.48) | 17.5% (3.20) | 19.5% (18.6) | 26.0% (43.1) | 27.5% (45.1) | 21.4% (36.9) | 27.0% (45.4) |
| `k_fill_s0_dyn` (s0 `384×128`) | — | — | 13.2% (12.5) | 11.2% (18.6) | 10.7% (17.6) | 13.2% (22.7) | 10.8% (18.1) |
| `k_resieve_scatter*` | 14.2% (0.42) | 14.2% (2.60) | 9.4% (9.0) | 7.9% (13.1) | 7.1% (11.6) | 9.2% (15.9) | 7.4% (12.5) |
| TD bitmap prep (`group+scan+emit+sum`) | 1.7% (0.05) | 1.9% (0.34) | 6.2% (5.9) | 6.5% (10.7) | 7.2% (11.8) | 7.0% (12.0) | 6.4% (10.8) |
| `k_apply_sparse` + ovf (s0) | 6.1% (0.18) | 5.3% (0.97) | 5.2% (5.0) | 3.5% (5.8) | 3.4% (5.6) | 5.3% (9.1) | 3.4% (5.8) |
| `k_cofac_ecm` (100% solo) | 1.7% (0.05) | 5.6% (1.02) | 4.3% (4.1) | 2.9% (4.7) | 1.9% (3.1) | 3.1% (5.3) | 3.6% (6.0) |
| `k_td_scan` + `norm` + `rec` + `cls` | 8.4% (0.25) | 7.2% (1.32) | 4.8% (4.5) | 3.5% (5.8) | 2.4% (4.0) | 2.4% (4.1) | 2.5% (4.2) |
| `k_transform` | 4.7% (0.14) | 7.8% (1.43) | 3.3% (3.2) | 1.5% (2.5) | 1.8% (3.0) | 1.7% (3.0) | 1.6% (2.7) |
| `k_intersect_compact` | 1.0% (0.03) | 1.2% (0.22) | 1.2% (1.1) | 1.3% (2.1) | 1.0% (1.7) | 1.1% (1.9) | 1.1% (1.8) |
| card idle (steady mid) | 14.9%* | 2.31% | 0.42% | 0.34% | 0.25% | 0.29% | 0.28% |

*\*`c135` trace ran at host load 7.7 with CUPTI overhead across ~35 tiny launches/q; quiet `c143.i14` steady idle in finding 181 is 3.53%.*

*(Earlier Nov 28 finding 169 table on `77e73886` before rows 50p2 and 60–66: `de222` `69.3`, `nfs` `96.9`, `AS276` `111.2 ms/q`, with `k_td` 5.5–12.7%, `k_cofac` 3.2–9.7%, `k_fill_atomic` s0 12.4–15.9%.)*

What binds each, on the 5070:

- **`k_fill_atomic` (side 1) is bound by L2 request rate, additive per request**
  (finding 148): side 1's time splits walk 16-21%, atomic 41-50%, store
  29-43%. Beside apply at greatest priority, with the full 4608-block grid, the two
  overlap 96% but apply slows from 9.5 to 17.0 ms: +28-30 ms/q of wall. Confined
  `--slab-fill-ahead` (within-q finding 160, across-q finding 177; default on
  every sm_120 card at 384 blocks per 30 SMs = `614 × 32` on the 5070) hides
  every side-1 slab fill beside side-1 apply. Redesigning side-1 slabbed fill
  with Row 64's toolkit (`k_fill_s1_lab`, finding 183, row 67) cut `s1_ah` by
  33–41% (`57→34–38 ms/q`), yet regressed wall time (+0.6% to +16%) on every
  variant, grid, and delay/phase shift: full-grid solo side-1 fill is already
  L2-bound (−1.1% only), higher per-warp atomic MLP chokes co-resident
  `k_apply`'s LSU/L1/L2 pipes (`apply +4–10 ms/q`), and shifting fill out of
  `k_apply` into L2-bound `k_fill_s0_dyn` loses 2:1 (`fill0 +25 ms/q`). Side 0's
  gated slabbed fill runs `k_fill_s0_dyn` (`384 × 128`, interleaved `uint2`,
  `--fill-gate-shift 2` on ≥ 48 MB L2, finding 179), hitting 80–91% L2 solo.
  One launch for both tiers (`--fill-merge`) and the 5/7 gcd skip are what
  landed (finding 150). On the 3060 the fill grid is worth up to 19% (row 44).
- **`k_apply` is issue-bound** (79–80% SM solo on side 1 `NORM_INTERP`, 82–83% on
  side 0 `k_apply_sparse`, findings 110-111, 167, 170, 182), with bucket-record
  loads (`long_sb` 10–13%), `__syncthreads()` barriers (12.5%), and the small-sieve
  tiers leading; occupancy was the cheap win (`__launch_bounds__(512, 3)`, finding 75).
  The two big kernels want opposite tuning: do not carry a conclusion from one to the other.
- **`k_transform`** is balanced (issue 61%, DRAM up to 52% at I16); its
  inverse uses branch-free 2-bit windows and `__umulhi` since finding 155 (row 47).
- **`k_resieve_scatter_coarse`** (`144 × 512`, dynamic warp work-stealing + lazy
  `primes[k]`, finding 176) hits 60–68% SM and 95–96% occupancy solo (`2.07–2.31 ms/slab`),
  but in pipelined runs is delayed by 3 redundant 64 MB bitmap passes (`k_group_counts`,
  `k_emit_ranked`, `k_build_summary_g`: `543 µs/slab` solo → `10.7–12.0 ms/q` under
  `k_fill_s0_dyn` contention) and then locks `k_apply_sparse` off the SMs (`2.0–5.1 ms/q`
  solo); row 68 is the active exact lead.
- **`k_cofac_ecm`** (row 62, findings 173-175: flat warp-converged loop, refill,
  late-round lane groups) still runs with 0% overlap (host blocks in `cofq_flush`),
  now 3.5–6.5% of I16 wall (3.0–5.6 ms/q). Full-chunk `ncu` on `AS276` (finding 182)
  shows `L=4` at **68.0% SM, 24.2/32 active lanes, 99.3% L2 hit** (top 12 lines all
  inside `mz_mul<4>`'s PTX carry chain) and `L=3` at **64.6% SM, IPC 2.05 vs 1.71**;
  row 69 is the open exact mixed-width 3/4-limb replay lead.

**Card idle** is 0.25–0.42% at I16 (finding 182), 2.3% at c183, and ~3.5% on a quiet c143.i14 after finding 181 (`opt4` shared host prep). What is left at small jobs is listed in row 33 and item 4.

**The final metric is time to a filterable matrix**, not raw relations/s:

```
new time / old time
  = (new ms/q / old ms/q)
  * (new required usable relations / old required usable relations)
  / (new usable relations/q / old usable relations/q)
```

LPB directly expands the possible large-prime ideal universe and therefore the
column and singleton burden during filtering. As a scale indication only,
`pi(2^(b+d))/pi(2^b) ~= 2^d*b/(b+d)`: 32 -> 33 is about 1.94x and 32 -> 35
about 7.31x. Those are **not** required-relation multipliers—a run does not
sample the entire prime universe—but they show why extra raw yield cannot be
credited without filtering. MFB does not directly enlarge the ideal universe
at fixed LPB, but admitting more and larger 3LP products can still raise the
required surplus. A change that shrinks the sieve area per q (a shorter J, say)
has to be priced the same way: it needs more special-q for the same relations,
at higher q where yield is lower and duplicates more common. Measured at c135 (finding 157): J=3072 +5.9% and J=2048 +12.7% process
time to purge's target; J=4096 stays.

### Work status

| item | status |
|---|---|
| A=32 by j-slabbing, state carried across slabs | **done 2026-08-24**, tuned to 2026-08-26, validated at NFS@Home's own shape 2026-09-01 (finding 82) |
| A=32 as ONE unslabbed rectangle | not wanted: finding 78 makes the slabbed path the faster one |
| 64-bit large-prime outputs and gates | **done 2026-08-17** |
| per-side `mz<3>` / `mz<4>` dispatch | **done 2026-08-18** (finding 70) |
| ECM on every side, effort ladder by `lpb`, per-side plan, 3LP abort | **done 2026-10-21** (findings 125-126) |
| PTX carry chains, then the even/odd products | **done 2026-10-21** (finding 125) and **2026-11-09** (finding 153) |
| cofactor outcome reporting (`split / dead / stuck`) | **done 2026-08-19** |
| C208 validated against a 1.5B-relation GGNFS corpus | **done 2026-08-19**, 99.97% recall (finding 69) |
| 384-bit exact norms, `BN_LIMBS` a build knob | **done 2026-08-27** |
| `normscan` band width survey, wired into `testsieve.sh` | **done 2026-08-27** |
| in-process GPU factor-base generation | **done 2026-08-24** |
| a complete factorisation from our relations | **done 2026-08-05**, a C123 (`work/c123run/msieve.log`) |

## Validated

| | what | where |
|---|---|---|
| **Golden suite** | `./cofcheck.sh` — c183 q=120000053 and the width, method, tier-cut, skip and gate cases, exact relation counts, not ranges | `cofcheck.sh` |
| **Install gates** | `abcheck.sh` (36 runs over four job sets, relations byte-identical against the installed binary), the c135 20,000-q reference (1,855,599 relations, all reconstructing), `kill -9` resumes and clean stops back to that reference, SNFS301, `make check`, `fillcheck.sh`; SASS and resource identity outside the kernels a change touches | `bench/*.sh`, `work/*/gate.sh` |
| **Product gate** | `mz_mul<3>`/`<4>` against a bit-serial reference, with mutants for every carry | `make mulcheck` |
| **Reconstruction gate** | every emitted factor divides, is prime, is within lpb, `gcd(a,b) == 1`, and both norms rebuild to exactly 1 | `--check-relations` |
| **Transform gates** | root transform against its definition, over a real factor base; the fast path against the general path exactly | `fbtest` |
| **Band runs** | c147: 1340 q → 159,837 relations, both sides PASS | 5070, 5090, 4090, A100 |
| **Real job** | snfs236, ~20M relations before deliberate interruption | 5070 |
| **Full NFS factorisation** | C123 sieved entirely by us, filtered and solved by msieve: `p42 * p82` | `work/c123run` |
| **`A = 32`** | AS276 at `2^17 x 2^15`, 8 slabs: 1,322/1,322 norms rebuilt, rectangle confirmed from the relations (finding 82) | 5070 |
| **Completeness at `A = 32`** | AS276 at GGNFS's own `2^17 x 2^15`, 8 slabs, 30 q: 4,563 of GGNFS's 4,564 relations found (99.98%), no loss at any slab boundary (finding 100) | 5070 |
| **Older cards** | GTX 1080 (sm_61) and RTX 2080 Ti (sm_75): `--verify-only`, `fbgen_gpu`, `cofcheck.sh` and a c183 band reproduce the 3090/4090 counts (item 15) | k8s pods |

Cards with measured band data: **RTX 5070** (WSL2, the development card),
**RTX 5070 Ti Laptop** (WSL2, 115 W; finding 139), **RTX 5090**, **RTX 4090**,
**A100 80GB** (native Linux), an **RTX 3090** via an external reporter, and
`tune.sh` reports from a rented **RTX 3060** and **RTX 4070 SUPER** (row 44).

`--check-relations` runs on a machine with no GPU.

## Measured, and what it means

- **Against cado-gpu** (row 27; latest finding 147, 2026-11-01, installed
  `0c7dda1f`, quiet host, raw relations per second at equal yield, its
  `p < 96` skip off): cado-gpu 1.031x ours at c135, within the rounds' noise;
  ours 1.139x cado-gpu at I16. Findings 150 and 153-154 have landed since and
  have not been compared. CADO's `p < 96` skip is worth 1.13x (c135) to 1.27x
  (I16) per relation to it (finding 124). CADO's ~8 CPUs are GPU-feeding
  threads spinning in `cudaStreamSynchronize`; its real host work is ~1.2
  cores, and ours is under one.

- **Against GGNFS on the CPU** (item 0): on this box, c183 I15e, GGNFS at 16
  workers, **~3x the time and ~2.8-2.9x the whole-box energy** per unique
  relation, on two rectangles and three q (findings 71, 83, 87, 2026-08/09).
  The GPU side is several times faster since (findings 100-154); the margin
  has not been re-measured. **Yield matches GGNFS at matched geometry**:
  46.09 against 46.47 relations per (q, rho) pair on the c183 (finding 57),
  0.979-0.981 of GGNFS's on the C194 at all four matched rectangles (finding
  65), and 99.97-99.98% recall on AS276 (findings 69, 100).

- **Geometry: the GPU prefers smaller areas than the CPU, and buys area with
  I.** Doubling J at fixed I costs 2.03x the time for 1.47x the relations
  (finding 57); the CPU's reason for large rectangles is amortising its per-q
  root transform, 12% of its wall and about 1% of ours. At equal area the wide
  rectangle beats the square, +11.7% relations at `2^28` and +16.3% at `2^30`
  for −0.3% device time and less VRAM (findings 64-65), because `i`
  multiplies the shorter vector of the reduced q-lattice. Take the larger J
  only when the q range, not speed, binds.

- **Our relations filter and factor.** The C123 `223187...173681` was sieved
  entirely by this siever (29,933 special-q over `[400000, 800000]`, CADO for
  polynomial selection, msieve for everything downstream) and msieve took it
  to `p42 * p82` on 2026-08-05: 29,339,493 relations, 24.0% duplicates,
  22,387,804 unique, 849,784 cycles against 825,717 needed (2.9% surplus).
  It settles that the relations are filterable and sufficient; it does not
  say how many unique relations GGNFS would have needed.

- **The C143 campaigns** (findings 105, 107, 108; 2026-10-12/13): both
  sievers' completed 78M-raw campaigns hold 54.24M (CADO) and 54.35M (ours)
  unique relations; with CADO's skip off the two I13 relation sets overlap
  99.9%, and our extras are marginal (87% with two algebraic large primes).
  Singleton removal on both is row 15.

- **Choosing lpb and the relation target** (findings 98-99). Per-step growth
  in required relations, controlled on Murphy-E, is 1.62-1.74x (finding 99),
  so the lower `lpb` rung wins across essentially the whole range, by under
  1% at the bottom to 9% at the top; Kyle's 1.75-1.80 rule is mildly
  conservative, and the ideal-count model's 1.94x is an upper bound. The
  harness counts raw relations per q while targets are unique: the two
  sources disagree on the level of that correction (~59% unique on a 6x span
  by Kyle's dedup sheet, ~78% by msieve's duplicate line on the same 40 jobs,
  most likely because NFS@Home dedups server-side first) but agree on the
  slope (GNFS ~1 pt per `lpb`, ~9.8 pt from a 3x to a 6x span), so rankings
  are safe and absolute GPU-day counts are not. AS276 factored at `33/35`,
  A=32, on 1.671B raw relations over q = 80-427M, 0.913x the target this
  project carried. Compare a current c183 build against finding 70's applied
  table (14.30 ms/q stage; 14.60 in finding 98), not its sweep row (19.71,
  `mfb 93` rather than the shipped 92).

- **Power and the undervolt.** The card has run at stock since 2026-09-11
  (the undervolt was removed on Kyle's hypothesis that it caused this box's
  hangs; the hangs are the card's, item 12d). Numbers taken 2026-08-17 to
  2026-09-11 are undervolted: stock is 5.10% faster and draws 29.57% more
  (finding 94). Whole-box rel/J needs the UPS meter (item 6), so the
  cross-card rel/J table from rented machines is board-only, an architecture
  note and not a verdict input: by board power the 5070 and 5090 tie (28.1
  against 29.5) and the 4090 trails (18.1); with this box's host constant the
  5090 would lead by ~1.3x.

- **Fill does not scale with SM count** (findings 52, 76, 81): a 5090 has
  3.5x a 5070's SMs and returns far less on fill, against 3.33x on the
  transform and 2.01x on apply. At 1152 blocks (finding 52), 32 threads per
  fill block were necessary: the 5090 cost 23% at 256 threads.

## Known defects

- **Remaining-norm approximation.** The largest-term approximation differs from
  the true rectangle maximum by ~2 bits and costs ~0.13% of CADO's relations.
  The band-wide fixed scale (derived from the band's first q and carried in the
  checkpoint) is a second, unchecked approximation. This is the main known
  yield loss; item 5.
- **Duplicate share 15.8–25%** from sieving the full special-q-side factor
  base, at ~1.34x the downstream TD/cofactor work for the same unique yield.
  These are whole-FB-band numbers: raw inflation runs 1.0021x on the c147's
  0.4%-wide band, 1.1877x on the c151's full-FB band and 1.2325x on the snfs2
  corpus. Truncating at `q` does not fix it (finding 67): on a real 275M-relation
  band it removes only 1.78% of the duplicate finds, and on a band stopping
  below `lim` it destroys more unique relations than it saves. A corpus can
  also carry duplication that is not ours (the snfs2 corpus holds a
  hand-stitched restart's re-sieved window, 1.4%); the `k = 1` stratum
  detects it.
- **Under BOINC every suspend quits a GPU task without a checkpoint**, so each
  suspend loses up to ~30 s of sieving at c135 and a minute or more at I16.
  Handling BOINC's quit as a clean stop is open with Greg (row 35).
- **Pipelined 2,1147+ sometimes takes another 1.1-1.3 GB after setup** that is
  none of the program's allocations; cause not identified (row 32).
- **`--mode twolevel`'s `k_fill_l1` has a live race** and has never been
  swept; benchmark-only, nothing in `--pipeline` reaches it (item 17).
- **Power is board-only** in every cross-card figure; host draw is measured
  only on this box (item 6). The A100 has no sampled power.
- **Host contention.** On the 9800X3D it costs a few percent at the geometry
  we run: ~3% near one runnable thread per logical CPU, ~6% at 1.7x (finding
  96, c183). On a 4-core i5-2500K the cost is time-slicing: competing work at
  nice 0 on twice the cores costs C143 37%, C147 22%, C183 6.7%, and at nice 19
  1.6%, 0.8%, 0% (finding 152). GPU counters are blind to it: quote
  `acc/wall` (run log and band summary) beside any timing from a shared box,
  and never compare wall clock across boxes without host load on both.
  Finding 53's much larger c147 figures remain unexplained.
- **`normscan.c`'s calibration comment for the 2,1139+ octic does not
  reproduce** ("98 bits clear, beta 5.0" beside a measured beta 5.9; the 2026-09-01
  survey gives 49.5-57.5 bits clear at beta 5.96-5.99). No behavioural defect:
  the verdicts are the intended ones. Flagged in place; re-derive from a fresh
  survey before tightening the rule.
- **A RESUMED band's ETA was wrong by the resume offset and GREW with elapsed
  time instead of shrinking — FIXED, BUILT AND INSTALLED 2027-01-01 in
  `c703764a`** (gated: `abcheck` 43/43 byte-identical, which is the expected
  result for a display-only change -- the fix moves no record, so identity is
  the whole assertion available and the validation table below is the rest)
  (found on `work/AS3366-2281`, which reported `eta=0.21h` against
  a true 4.27 h). `pipeline.cuh` computed `eta = el * (1/frac - 1)` where `el`
  is THIS SESSION's elapsed (`host_ms() - t_band`) but `frac` comes from
  `pipe_progress_fraction`, which by design measures the operator's WHOLE band
  including the q completed before the resume. So it credited the whole band's
  progress to the current session's runtime: at resume `frac` is already
  `frac_resume`, making the ETA a straight line through the origin in elapsed
  time (the AS3366 job read 2m, then 10m, then `eta=0.21h` at +300 s, all
  nonsense). The comment 15 lines above warns about exactly this mixing and
  `rps` avoids it correctly with session-only `mine/el`; only the ETA mixed the
  two clocks. **Why it survived this long: it is correct on a band's FIRST
  session** (`frac_resume` = 0 makes the two formulas identical) **and it
  self-corrects as `frac -> 1`**, so it only misreads in the middle of a
  resumed run — which is never the moment anyone checks it against a stopwatch.
  Fix: divide by the session's own progress delta,
  `eta = el * (1 - frac) / (frac - frac_band_start)`, with `frac_band_start`
  taken once beside `t_band` from the same function with this session's
  counters zeroed (so it is right in all four of its branches, not just the
  q-range one); non-finite until the session has moved the fraction at all, so the
  run log prints `eta=--` and the console prints `ETA inf` rather than a
  confident `0h 00m` (`ETA inf` is now the first report of every resumed band,
  which is intended: it is not a number anyone can act on). **Validated against
  the completed band** (52 run-log records, 4.35 h, `work/AS3366-2281/sieve.runlog`):
  old mean |error| **47.5%**, max 95.1%, and still -27% at 96.9% done; new mean
  **1.7%**, max **3.6%**. Cosmetic only — no effect on sieving, relations or the
  checkpoint — but it misreported every resumed long band, which is most of them.
- **Environment.** Restart WSL (`wsl --shutdown`) after any Windows display-driver
  update before trusting anything measured here (an update under a running
  session once left `nvidia-smi` segfaulting while CUDA still ran), and do not
  compare absolute timings across a driver or toolkit change: interleave
  against a fresh same-session baseline. Windows-side GPU users are invisible to
  `nvidia-smi` in WSL: a Firefox tab at 4.0-4.4% of the 3D engine coincided
  with runs 6-8% slower (finding 137). Read the Windows GPU Engine counters.

## Open experiments, in order

**This list is the task list of record.** Session-local task trackers do not
survive; if work is worth returning to, it belongs here. Two lists drifted
apart once already — items 7–9 below existed only in a chat session and were
absent from every document in the repo.

### NOW / NEXT — agreed 2026-09-03, updated 2026-11-10

The numbered list below is the full record and contains many *closed* items;
this block is the short open-only view. Order is by what is actually blocking,
not by size. Closed rows here and closed items below are cut to their outcome,
their finding and anything they left open (rows 1-32 on 2026-10-29, the rest
on 2026-11-10); the finding in `RESULTS.md` has the rest.

| # | do | needs | state |
|---|---|---|---|
| 1 | Add and run a `PIPE_Q_SKIP` gate | local GPU, minutes | **DONE 2026-09-04, finding 93** — `skipcheck.sh` / `make skipcheck`, 4 cases, all pass at `BN_LIMBS=4` |
| 2 | Three doc fixes: RUNBOOK fill grid, README BOINC checkpoint, STATUS rho/ECM | nothing | **DONE 2026-09-03** |
| 3 | Extend `walk_cases[]` to `{15,32768}` and `{16,32768}`; comment the `uint32_t xmax` ceiling | nothing | **DONE 2026-09-05** — four production geometries added, 12 cases pass; the `I*J <= 2^31` ceiling (`check_one()`'s `uint32_t xmax`) is commented in place |
| 3b | Decide whether a capped band should advance faster than ~`PIPE_SKIP_MAX` q per invocation | policy | **DECIDED 2026-09-05: it should not advance at all** — a capped band exits `BENCH_EXIT_UNSUPPORTED` (3), so a client stops reissuing it to the same app version |
| 3c | Exit outcomes: a finished band, a checkpointed stop and a too-narrow build must not all be `boinc_finish(0)` | nothing | **DONE 2026-09-05, untested under a real BOINC client** — `enum bench_outcome` (`bench.h`): stop → `boinc_temporary_exit`, cap → `boinc_finish(3)`, only a completed band reports fraction 1.0, and `--stop-file` defers at startup (`skipcheck.sh` case C). The `HAVE_BOINC` branch is type-checked only against a stub `boinc_api.h`. Open with Greg: `boinc_temporary_exit`'s signature against upstream, and the convention for "build too narrow" so the scheduler reassigns to a wider app version |
| 4 | Three-position `--qspan` delay calibration (before first launch, between, after last) | local GPU, idle box | **optional** — settles the unreconciled `wall - span`; frame it as testing event-endpoint/submission semantics, not as perf work |
| 5 | Next rental: **concurrent fill primary, concurrent resieve as a second arm**, interleaved, fresh baseline | rented card (3090/L40S/4090) | **ANSWERED ON A 5090, 2026-09-10, finding 94** — `--fill-concurrent` (the two sides on two streams): −7.62% of wall on c183 I15e; rel/J withdrawn, the 5090's only power reading (`board=`) being aliased by tens of percent |
| 6 | Leave `pipeline.cuh:1924`'s `cudaDeviceSynchronize` alone | — | **decided, no action** |
| 7 | Stop sieving positions `gcd(i,j)` rules out | local GPU | **DONE 2026-09-23, finding 100, now the default** — `--sieve-skip 2`: wall −12.3% (c183), −13.1% (C194), −10.0% (AS276 I17), byte-identical; `--sieve-skip 0` restores the old behaviour |
| 8 | Profile the fused small-prime sieve | local GPU, `ncu` | **DONE 2026-09-23, finding 101** — the block tier's per-entry setup shared by warp shuffle: apply −24%, wall −9.3% (c183), −7.8% (C194), −7.0% (AS276), byte-identical |
| 8a | Share the warp tier's setup; fix the block tier's load balance | local GPU | **DONE 2026-09-23, finding 102** — the warp tier's setup shared too: wall −1.7 to −2.9%, byte-identical. Rotating the block tier's start thread was slower and is dropped |
| 8b | Pattern-sieve the tiniest moduli | local GPU | **stages A and B DONE, findings 129 (`--tiny-fold`, powers of two <= 32) and 131 (`--tiny-table`, 3, 5, 7, 9), both default** — apply −3.8 to −7.8% and −2.6 to −4.5%. Dropping {1,2,3,4,5,7} outright would be worth at most ~15% of apply. Left: the fold's remaining per-entry cost (row 29) |
| 9 | Reclaim bucket VRAM freed by the skip | local GPU | **DONE 2026-10-27, finding 132 (`--row-cap`, default)** — each bucket region gets its row class's share, the array 67.4% of the uniform one (row 32) |
| 10 | Lazy / bounded norm evaluation | local GPU | **parked by finding 104** — five byte-identical designs; the best takes c183 wall −4.3% but C194 apply +3% and AS276 +16%, and a per-side switch does not help, so none ships. Next: why barrier stall grows with job size (in the lazy designs only: the shipping eager `k_apply`'s falls with job size, 1.73 → 1.42 → 1.23 per issue at C135, C148 and I16. The tier cuts raised it, a net win, and restoring the lost issue rate would save about 0.6-0.8% of wall; finding 147). Patches `bench/attic/lazy_norm_v4.patch`, `lazy_norm_v5.patch` (default off). A different lever, row 36: side 0's norm gated by side 1's survivors |
| 11 | `--bkthresh` below `I` | nothing | **FIXED 2026-09-23** — below `I` it silently lost relations (the Franke-Kleinjung walk needs `p >= I`); now refused at startup and in `run_pipeline_impl`, and capped at 2^30. Raising it is correct but not faster |
| 12 | Complete blocking event waits and measure host CPU use | CPU/API trace; idle and contended C143 + C183/C194 bands | **parked 2026-11-04, Kyle's call: freeing part of a core is not worth wall time, so the blocking events are not built and `--blocking-sync` stays opt-in.** Proposed 2026-10-12: NFS@Home objective is sustained use below one logical CPU. Existing `--blocking-sync` leaves default event waits spinning. Then evaluate fewer count readbacks, CUDA graphs and a bounded queue driven by one host thread. [Item 4](#low-cpu-plan), [finding 106](RESULTS.md#finding-106--a-plan-for-lower-cpu-use-event-waits-fewer-handoffs-then-queued-gpu-work). **Native Linux, 2026-11-04 ([finding 151](RESULTS.md#finding-151--on-native-linux-a-blocking-wait-sleeps-0003-of-a-core-over-10-ms-waits-at-23-µs-more-per-wake-plain-events-spin-at-a-full-core-under-every-schedule-flag---blocking-syncs-included-as-finding-106-said---blocking-sync-already-takes-c143-from-100-to-069-of-a-core-on-the-3060), rented 3060):** a blocking wait sleeps (0.003 of a core over 10 ms waits, ~23 µs more per wake). Plain events spin at a full core under every schedule flag, so the existing `--blocking-sync` leaves them spinning. Even so, it takes C143 from 1.00 to 0.69 of a core, with wall 0 / +0.7% over two rounds. Not built: under `--blocking-sync`, the host-awaited events created with `cudaEventBlockingSync`. **Not checked on WSL2** (CADO's sievers spin at 80-90% of a core with blocking sync on, finding 107; `work/waitbench/run.sh` on an idle 5070) or on native Windows |
| 13 | Fix fill's tail, gate side 0's fill | local GPU | **DONE 2026-10-13, finding 107, now the defaults** — row-banded fill (`--fill-rows`) and resieve (`--resieve-rows`), CADO's side-0 fill gate (`--fill-gate`): C143 first band −25.7% (I13) / −10.5% (I14), c183 −6.4%, C194 −5.5%, byte-identical |
| 14 | Several special-q in flight | local GPU | **DONE 2026-10-13, finding 108, now the default** — the next q's sieve runs under this q's TD: C143 −19.6% (I13) / −12.8% (I14), c183 −8.1%, byte-identical. Multi-slab plans: row 17 |
| 15 | Filter both C143 campaigns | CPU (msieve or CADO purge) | **open** — 54.35M against 54.24M unique; our extras are marginal 2LP relations. Excess after singleton removal prices them |
| 16 | `--fill-concurrent` against the gate on wider cards | rented card | **answered on the 5070 at C143, open elsewhere** — at C143 the flag (gate off) was 1-2% faster than finding 107's default (9.08 vs 9.26 ms/q at I13), but the two-q pipeline beats both (7.46) and the flag excludes it (finding 108). Not measured on slabbed jobs (C194 and larger), which are pipelined too now (finding 109), nor on wider cards |
| 17 | Overlap across slabs for multi-slab plans | local GPU | **DONE 2026-10-13, finding 109, default** — each slab's sieve runs under the previous slab's TD: C194 −2.6%, the NFS@Home lpba-34 I16 job −4.2%, byte-identical |
| 18 | Profile apply at I16 (the NFS@Home geometry) | local GPU, `ncu` | **DONE 2026-10-14, findings 110-111** — apply at I16 costs per position what it costs at c183 (issue-bound at ~88%). The load hoist (apply −2.7%) and the two-step tail (apply −2.4 to −3.1% at I16) are landed; the threshold scan followed in finding 117 (row 22) |
| 19 | Price CADO's overlap compression before building a deeper queue | local GPU, `nsys` | **answered 2026-10-14, findings 112-114** — mostly our card idling, not CADO's overlap compression: at C143, equal yield, 1.38x CADO per raw relation, per kernel 1.12x; two of the three host waits per q removed |
| 20 | The NFS@Home I16 job against cado-gpu before TD in async phases | local GPU, `nsys` | **measured 2026-10-16, finding 115** — at equal yield 1.22x CADO per raw relation at I16; neither card idles, so the gap is kernel work, most of it cofactorisation |
| 21 | Resieve + scatter and transform at I16 (finding 115's kernel leads) | local GPU, `ncu` | **DONE 2026-10-16, finding 116** — the transform's inverse branch-free (7.43 -> 3.13 ms/q at I16, under CADO's 3.37) and a shared-memory filter for the resieve (33.6 -> 20.9 ms/q): pipelined wall I16 −9.7%, C194 −7.6%, c183 −7.9%, byte-identical |
| 22 | Exact wins outside CADO: anything duplicated, read twice or waited for | local GPU, `ncu` | **DONE 2026-10-16, finding 117** — apply's threshold scan takes two cells per lane, and two whole-bitmap clears go: `k_apply` −7.6% at I16 pipelined, byte-identical |
| 23 | Side 0's resieve from its gated bucket records | local GPU | **DONE 2026-10-18, findings 118-119** — `--resieve-scan` (default with the fill gate): side 0's resieve reads its gated bucket records instead of walking its factor base: pipelined wall I16 −4.0%, C194 −3.2%, c183 −2.8%, C143 −6.6%, byte-identical |
| 24 | Card idle after findings 116-119, async TD's memory cost, and two host waits | local GPU, `nsys` | **DONE 2026-10-20, finding 120** — card idle C143 10.1%, I16 2.0%; two thirds of C143's is host work at the q boundary. Async TD needs no buffer doubling. Two small waits removed, wall within noise |
| 25 | The q boundary at small jobs, and a c135 against cado-gpu | local GPU | **DONE 2026-10-20, finding 121** — `--q-prep auto` (default): when a q's sieve has finished by the time the host reaches it, the next q is prepared during that q's TD. c135 −4.5% (host load ~10), C143 −0.8%, byte-identical |
| 26 | Small jobs: why cado-gpu is 2x per special-q at c135, and fill ahead | local GPU, `nsys`, `ncu` | **measured 2026-10-20, finding 122; fill ahead DONE, finding 123 (default under `--q-pipeline`)** — cado-gpu's 2x per q at c135 is concurrency, not kernel cost (3.66 against 3.56 ms per q isolated). Fill ahead prepares the q after next during this q's TD: C143 −7.0%, c135 −6.3%, c183 −1.3% on a quiet host. Idle work since: row 33 |
| 27 | Where we stand against cado-gpu at equal yield (its `p < 96` skip off) | local GPU | **measured 2026-10-20, finding 124** — quiet host, raw relations per second: cado-gpu 1.12x ours at I16, 1.37x at c135, yields equal within 2%; its `p < 96` skip is worth 1.13x (c135) to 1.27x (I16) per relation to it. **Latest, 2026-10-29 (finding 137, `7cb58341`, Windows clock):** cado-gpu 1.19x ours at c135 (1.26x in finding 133), ours 1.066x cado-gpu at I16 (1.015x in finding 127); the emitter change after it is worth −5.1% at C135. **Latest, 2026-11-01 (finding 147, `0c7dda1f`, same method, 6 rounds, with `7cb58341` as an anchor that reproduced finding 137's ratios within 1%):** cado-gpu 1.031x ours at c135, within the rounds' noise (it was faster in 4 of 6); ours 1.139x cado-gpu at I16 |
| 28 | Larger jobs: apply's slice cliff, and 2,1147+ | local GPU | **DONE 2026-10-21, finding 128** — slices start only where the log changes, so apply keeps its third block per SM on factor bases past ~30M entries a side: 2,1147+ wall −6.0%, apply −15.8% |
| 29 | The tiny moduli (item 8b) and an outside review's leads | local GPU | **stage A DONE 2026-10-21, finding 129** — `--tiny-fold` (default): pipelined wall I16 −4.5%, C194 −3.1%, AS276 −3.6%, c183 −2.9%, 2,1147+ −6.8%; stage B is row 31. Left: the fold's remaining per-entry cost. (Side 0's norm only under side 1's survivors was done as row 36, findings 140-141.) |
| 30 | Bucket records carry log p (finding 129's review, item 7) | local GPU | **DONE 2026-10-22, finding 130** — fill writes each prime's log into its bucket record and apply adds `r >> 16`; the slice table and its shared memory are gone, speed unchanged within ~1% |
| 31 | Small-sieve moduli 3, 5, 7, 9 from tables (item 8b stage B) | local GPU | **DONE 2026-10-22, finding 131 (`--tiny-table`, default)** — apply c135 −4.3%, c183 −4.4%, C194 −2.7%, I16 −1.6%; I16 pipelined wall −2.1% |
| 32 | Bucket regions by row class; the side-0 record index sized by them (rows 9, 28) | local GPU | **DONE 2026-10-27, finding 132 (`--row-cap`, default; `--no-row-cap` the uniform layout)** — each bucket region is sized by its row class, and side 0's record index shares the bucket's slots: 2,1147+ resieves every slab from records, wall −4.3% single-queued, −4.5% pipelined; bucket + index −10% (2,1147+) to −18-19% (c135, c183). Open: pipelined 2,1147+ sometimes takes another 1.1-1.3 GB after setup that is none of the program's allocations (cause not identified). Measured 2026-10-30 (finding 140): no class is undersized on the NFS@Home I16 job or SNFS301 (q 60-450M). Side 1's fullest region is 88-90% of its class's capacity on every job, and side 0's at most 85% on these two (SNFS301 at q 60M); 2,1147+'s side 0 reaches 86%. No overflow in 3,030 fills a side. An undersized class would show up only as skipped slabs (the exit status changes at 1,000, `PIPE_SLAB_SKIP_MAX`), so the skip counters remain the gate |
| 33 | Small-job idle at c135: cross-stream waits and late launches | local GPU, `nsys` | **DONE 2026-10-28/29, findings 133-137** — c135 idle 8.4% -> 3.6%; C135 −1.9% then −2.9%, C143 −0.7% then −1.1%, relations identical. `--td-ahead` (TD's pass ahead, default; `bench/qhcheck.sh`, card needed). Open, each under 1%: the fill prologue's copies and memsets on `st_sv` (0.3%) and the memset before the early apply (0.2%), one zeroing kernel built in `work/hold/src/` (`PIPE_ZERO`) and not measured; TD's survivor-count round trip (0.42% at c135, item 4); single CUDA calls stalling 1-13 ms on the host (~1% of one C143 run) |
| 34 | The cofactor flush's relation output | local GPU, `nsys` | **DONE 2026-10-29, finding 137** — relations formatted by hand instead of `fprintf`/`qsort` (0.195 -> 0.053 ms/q at C135): C135 −5.1%, C143 −4.5%, C148 −2.7%, C183 and I16 flat, byte-identical. Follow-ups rows 35, 37, 38 |
| 35 | The `--cofactor` band's in-loop checkpoint | local GPU | **DONE 2026-10-29, finding 138, Kyle's call** — the checkpoint after a mid-band flush waits at least 30 s (`PIPE_CKPT_MS`): c135 −0.7%, C143 −0.4%, C148 −1.3%; a crash loses up to ~30 s more sieving. Its crash gate found and fixed an unresumable crash before a band's first checkpoint (the resume sampler). Open, with Greg: handling BOINC's quit as a clean stop (Known defects) |
| 36 | Side 0's norm gated by side 1's survivors | local GPU, `ncu` | **DONE 2026-10-30/31, findings 140-141** — `--norm-gate`, default wherever the fill gate is: a cell whose bit in side 1's bitmap is clear starts at 0 with no norm. Wall −1.4% (SNFS301) to −3.2% (I16), byte-identical. The gate is a template parameter (`NGATE`): a runtime test cost both sides' apply 2.5-4.0% with the gate off |
| 37 | The cofactor flush's emit on a writer thread | local GPU, `nsys` | **DONE 2026-10-31, finding 142** — `cofq_flush` hands each batch to a writer thread; the next flush, every checkpoint and the band's end wait for it. Wall c135 −1.6%, C143 −1.3%, C148 −0.8%, I16 flat, byte-identical; c135's idle gap after a flush 42.0 -> 1.8 ms. The writer and watchdog threads start with every signal blocked (BOINC's SIGALRM) |
| 38 | The cofactor flush's tail rounds | local GPU, `ncu` | **reopened 2026-11-30 into row 62.** Closed 2026-10-31 (Kyle's call: not worth the complexity, finding 143): rounds 2+ then ran on one SM for ~27 ms a flush (~1.2% at c135, nothing at I16); spreading a round over the SMs made `k_cofac` +5.4%. Not pursued then: an asynchronous flush with a second queue (~86 MB), at most ~1.2%; curves in parallel (changes results). Both premises have moved: the late rounds are now 17-30% of ECM time on the I16 and 4-limb jobs (~55 ms of de222b73's first flush in finding 169's trace), and running a round's 8 curves on 8 lanes and committing the lowest one that found a factor computes exactly what the sequential loop does |
| 39 | The norm's degree as a compile-time constant | local GPU, `ncu` | **DONE 2026-11-01, finding 144** — `k_apply`'s init loop over a compile-time degree, one of eight copies picked per block: wall −1.5% (C135) to −3.0% (I16), byte-identical, 3 blocks/SM kept; sm_120 compile +17%. The tiny fold priced alongside (1.9-4.1% of a side's instructions), parked |
| 40 | The small-sieve tier cutoffs and the fill grid, re-swept | local GPU | **DONE 2026-11-01, finding 145** — `SS_BLOCK_CUT` 64 -> 36 (the floor) and `SS_WARP_CUT` 1024 -> 256: wall −1.1% (C1147) to −5.3% (C143), byte-identical. `--fill-blocks` 4608 stands. Measured on sm_120 only (row 44) |
| 41 | The tier cutoffs as runtime flags, and `bench/tune.sh` | local GPU | **DONE 2026-11-01, finding 146** — `--ss-block-cut` (33-128, default 36) and `--ss-warp-cut` (above it, at most 32768, default 256), host code only; `tune.sh` (Architecture). On the 5070 it keeps the defaults at C135 and C148 |
| 42 | Where findings 137-146 leave us | local GPU, `nsys`, `ncu` | **measured 2026-11-01, finding 147** — see row 27 and Performance accounting. Closed there: wider fill blocks (C135 +0.8 to +2.5%), the resieve coarse filter below 2^29 (+1.8 to +3.5%), `UNROLL` 8 (+0.4 to +2.0%), `k_apply`'s barrier stall (0.6-0.8%, not a lever) |
| 43 | Fill redesign: what binds it, and what a redesign buys | local GPU, `ncu`, `nsys` | **measured 2026-11-02, finding 148** — L2 request rate, additive per request (Performance accounting); fill beside apply +28-30 ms/q whatever the priority. `--fill-gate-shift` is job-dependent (C148 −1.05% at 1, I16 −0.67% at 2), default 3 kept. Not tried: a buffered two-level partition (sorted in shared memory, whole sectors written), estimated poor. What landed: row 45 |
| 44 | `tune.sh` on other generations | rented cards | **open; findings 149-150 and their follow-ups, 2026-11-02 to 11-04** — RTX 3060 (sm_86, 2 MB of L2): the tier defaults hold; the fill grid wins where the open bucket lines (4 MB at C183 and C194) outgrow L2: `--fill-blocks 589824` (every bucketed entry its own thread) C194 −19.02%, C183 −6.30% merged and −9.86% with `--no-fill-merge`; C143 (1 MB) loses. RTX 4070 SUPER (sm_89, 48 MB): `--ss-warp-cut 1024` on the larger jobs, C147 −2.94%, C183 −3.52%, C194 −6.64% (C143 wants 512-768, −1.70 to −1.98%), all in apply, 6 of 6; C194 also gains from 589824 (−4.17%, all in fill, so the footprint rule fails there), and the two add (−10.85%); C183 keeps the fill defaults. The 5070 (sm_120, 48 MB) loses with both (C194 589824 +5.83% on a quiet rerun; finding 145's sweep had the warp cut bottoming out at 256-384). The 3060 loses at warp cut 1024 even with fill out of the way (apply +1.6%); Ada's preference is unexplained. 2026-11-15 to 16 (finding 161): the NFS@Home I16 job on the 3060 takes the same grid, `--fill-blocks 589824` −23.4% (16.25M and 11.07M bucketed entries; the curve turns at 18.9M threads again), and `--slab-fill-ahead` loses beside the big grid (+6.3 points at 147456), so it stays off there. `tune.sh`'s stage 2 had recommended the two together (−14.1% against −21.8% for the grid alone); it now has to beat the best single setting too. 2026-11-17: saved tuning (`bench/tuned.h`, RUNBOOK "tune.sh saves what wins"): `tune.sh` writes its confirmed winner to the card's entry at that logI in `~/.config/cuda-sieve/tuned.txt`, and bench applies it to every `--pipeline` run on that machine, all or none: a speed knob given by hand sets the whole entry aside, since the knobs interact. Gated on the 5070 (`bench/tunedgate.sh` 47 of 47, three real tunes, `work/tuned/`). 2026-11-18, on the rented 3060 (334e4819, CUDA runtime 12.1): a real `tune.sh` on the I16 job saved `--fill-blocks 589824` (−23.59%); a re-tune found it again and rewrote it (−23.60%); and a plain run reading the file applied it, 536.73 against 702.24 ms/q with `--no-tuned` (−23.6%), relations identical. 2026-11-20, on the 5070 (sm_120, 48 SMs), an NFS@Home I16 job at J 16384 (region 14), through the ggnfs-distributed client's `tune` (6 rounds, load about 2): `--fill-gate-shift 2` −3.57% in stage 1 and −3.30% in the confirmation, faster in 6 of 6 rounds both times, saved to the 5070's entry at logI 16; gate shift 1 (−3.06%, 6 of 6) missed adoption by the defaults' 3.13% spread over the 40-minute stage (0.55% over the 4-minute confirmation); nothing beat gate shift 2 on top of it, and the fill grid lost at both ends (1152 +3.65%, 36864 +0.41%). On the I16 job at J 32768 (2026-11-18, 3 rounds, load about 11), gate shift 2 had been −2.42% but faster in only 2 of 3 rounds, so the defaults stood there. 2026-11-23 (`work/tune3060-20261123/`, `work/tune4060ti-20261123/`), through the client's `tune` on the 5070's 11-20 job (de222b73, 13.67M bucketed entries a side, 32768 regions): the rented 3060 (334e4819) took the ladders' first real run, from the grid's top 36864 to `--fill-blocks 589824` in three passes (1048576, the bound, −17.93% against −18.57%), and saved it with `--fill-gate-shift 2` (−2.80% on top of it), −20.84% confirmed; the client's next work unit applied it. A rented RTX 4060 Ti 16 GB (sm_89, 34 SMs, 32 MB of L2; c2d8d9f4), held by its host to 100 W of 165 (SW power cap active, SM 2535 MHz, its rated boost), load 42-64 on 80 CPUs: every warp cut from 384 to 2048 −3.1 to −4.4% (1024 best; −4.8% on top of the big grid), the fill grid −9.4 to −9.6% at 294912-589824, gate shift 2 only beside the big grid (+2.32% alone, −2.92% on top: stage 2's re-timing of every knob found it), `--slab-fill-ahead` slower everywhere; saved 294912 + warp cut 512 + gate shift 2 (ladder ties go to the step nearest the defaults), −16.15% confirmed. On C194 with the 4070 SUPER's arms: warp cut 512 −4.88%, 1024 −5.81%, 589824 −5.78%, the two −11.59% (4070 SUPER −4.92, −6.64, −4.17, −10.85%). So the second Ada card agrees on the warp cut, and the footprint rule fails on Ada a second time (32 MB of L2 against 4 MB of open lines, and still −9.5%); the 4070 SUPER's one loss with the big grid is C183 at logI 15 (+2.08%). On this job gate shift 2 won on those three cards. 2026-11-24 (`work/tune5060-20261124/`), a rented RTX 5060 8 GB (sm_120, 30 SMs; c2d8d9f4; load 0.6; the client's idle check needed `--force`, as nvidia-smi read 100% utilisation on the idle card at 36 W and 10 MiB), same job: no warp cut helped (384 +0.06% to 1024 +0.79%), the big grids lost (9216-36864 +0.6 to +0.8%; 1152 −1.05% alone, +1.15% beside the ahead fill), gate shift 2 lost (+3.07%, +3.14% beside the ahead fill), and `--slab-fill-ahead` won at 384 (−4.44%; 256 −1.05%, 512 −3.03%; the 48-SM rule scaled to 30 SMs gives 320, untimed); saved, −4.44% confirmed. So on a second Blackwell card the warp cut and the fill grid keep the defaults and the ahead fill wins. It reaches only machines that run `tune.sh`, so built-in defaults for fresh installs and BOINC volunteers stay this row's question. **BUILT 2026-11-24 as finding 162, Kyle's go-ahead (not installed: `bench/bench` is still `4b3b2cfb`)**, the defaults chosen per card: sm_89 warp cut 1024 (two Ada cards agree; two Blackwell cards and the Ampere one keep 256); the big fill grid where the data have it (sm_86 on every 4 MB job, one card; sm_89 at logI 16; never on sm_120, two cards); `--slab-fill-ahead` on every sm_120 card, at 12.8 blocks per SM: the 5060's best (384 for 30 SMs), and on the 5070 at this job 614 ties its default 512 (2026-11-24, `work/sfagrid-20261124/`: −0.10 to −0.63% in the 4 of 6 rounds clear of a Firefox burst, as finding 160 had 640 tie 512 at J 32768); the 5080 (84 SMs, 1075) is the third point. The fill grid's footprint rule against L2 is refuted. The gate shift depends on the card as well as the job (on this job 2 won on the 5070, the 3060 and the 4060 Ti, and lost on the 5060), so it stays with tuning. tune.sh now reads a card's defaults from its first run and times the arms around them (finding 162). `TUNED_POLICY` is 2 with it, so entries tuned under policy 1 (the 5070's) are declined until the card is re-tuned. 2026-11-24, a rented RTX 5070 Ti (sm_120, 70 SMs, c2d8d9f4, `work/tune5070ti-20261124/`), same job and range as the 3060: no warp cut helped (384 +0.06%, 1024 +0.80%), the big grids lost (9216 −0.15% and out after round 3, 18432 and 36864 +0.6%), the ahead fill won (512 and 768 −3.86%, 1024 −2.61%, 1536 +0.52%; the rule's 896 untimed, about −3.2% between its neighbours, so the per-SM count overshoots here), and gate shift 1 won (−4.54%; 2 −3.32%; the 5060 lost 21.5% at 1); saved, −8.41%. The card ran slow for its size (114.78 ms/q at the defaults; the 5070 runs this range in about 84 with the ahead fill on) because the host held its SM clock at 1582 MHz of 3090 (the 5070 runs 2932 under load; 109 W of a 250 W limit, no power or thermal cap active, only "Reliability"; Ryzen 7 5800X, PCIe Gen4 x8). That accounts for it (79% of the 5070's SM throughput, about 107 ms/q predicted against about 110), so its best ahead-fill count and gate shift do not carry over to a stock card. 2026-11-24, a rented RTX 4080 SUPER (sm_89, 80 SMs, 64 MB of L2; healthy: 2670 of 3105 MHz at 289 of 320 W; c2d8d9f4; host load 13.7-14.6, spreads 0.21-0.83%; `work/tune4080s-20261125/`), same job and range: the big fill grid won again (294912 −7.66%, 589824 −7.86 and −8.02%, 1048576 −7.11%; the footprint rule fails on Ada a third time, at 64 MB), the warp cut won again but best at 2048 (1024 −4.17%, 2048 −5.32%, 4096 −5.13%, 16384 +7.20%; beside 294912, 1024 −4.18% and 2048 −5.41%), against 1024 best on the 4060 Ti and the 4070 SUPER, so the default stays 1024 and the bracket arm finds the rest; the ahead fill lost beside the big grid (+2.4 to +4.9%), and gate shift 1 won beside it (−4.84%; 2 −3.57%; 2 wins beside the big grid on all three non-Blackwell cards on this job, but not on the 4070 SUPER's small jobs). Saved `--fill-blocks 294912 --ss-warp-cut 2048 --fill-gate-shift 1`, −17.15% (about 76 ms/q; the 5070 about 84 at its defaults); finding 162's defaults give it about −12%. 2026-11-26, the RTX 5080 (sm_120, 84 SMs; 5c503a0a, the first tune against finding 162's defaults; load about 20, spreads 0.36-1.40%; q 40000000:40002252; `work/tune5080-20261126/`): the ahead fill's 1075 (12.8 per SM) was best or level (768 −0.16%, 1024 −0.13%, 512 +1.90%, 1536 +1.29%, off +1.41%), so the per-SM rule holds on a stock fast card and the 5070 Ti's lower best was its clock cap; no warp cut helped; a moderate fill grid won for the first time on Blackwell (18432-294912 −2.0 to −2.2%; beside gate shift 1, 36864 −2.61%, and the tie rule saved 9216 at −1.93%), a gain that grows with the SM count across the four Blackwell cards; gate shift 1 won (−4.62%; 2 −3.49%), so on this job a shift below 3 wins on six of seven cards, all but the 5060. Saved `--fill-gate-shift 1 --fill-blocks 9216`, −6.56% against the new defaults. Still open: a second sm_86 or Turing card for the fill grid (a rented 3080 Ti was dropped for problems with the card); a second large Blackwell card (a 5090, or a stock 5070 Ti) before sm_120's fill grid grows with the SM count; and the gate shift on a second NFS@Home job before it could become a default |
| 45 | One launch for fill, the gcd skip on 5 and 7, and `tune.sh`'s larger grid | local GPU | **DONE 2026-11-02, finding 150** — `--fill-merge` (`k_fill_merged`, one-slab plans) and `--fill-skip57` (several slabs per q), output-identical. Wall against `0c7dda1f`: C135 −0.6, C143 −2.4, C148 −3.6, C183 −1.0, I16 −1.2, SNFS301 −2.0, C194 −1.5, C1147 −2.2%. `tune.sh` gains `--fill-blocks 36864`, `--fill-gate-shift` 1, 2, 4 and `--no-fill-merge`. Measured on sm_120 only |
| 46 | ECM products from Greg's gmp-ecm GPU branch | local GPU | **DONE 2026-11-09/10, findings 153-154; fat `bench/bench` `5512830e` installed 2026-11-10 09:41, Kyle's call** — the even/odd carry-chain products (Cofactorisation): wall AS276 −8.6%, I16 −1.6%, c135 −1.2%, relations byte-identical; mfb capped at 127. Then x_dbl's redundant product (13 -> 12 per bit): flush −3.7 to −4.7%, wall below the noise, byte-identical. Not adopted: Greg's param-3 ladder, the dedicated square (finding 154). Evidence `work/eomul/`, `work/xdbl/`, `work/sqr/` |
| 47 | The transform's inverse in 2-bit windows | local GPU | **DONE 2026-11-10/11, finding 155; fat `bench/bench` `2c590187` installed 2026-11-11 09:54, Kyle's call** — `pl_transform_fast_try`'s exponentiation in fixed 2-bit windows over `{d, d^2, d^3}`, still branch-free (21-24% fewer montmuls per inverse by the parity of q's bit length), and `pl_redc`'s high word by `PL_MULHI32` (`__umulhi` on the device; nvcc's 64-bit compare made a montmul 9 instructions where 6 do). On the device only `k_transform` changes (inverse loop 23 SASS instructions per bit -> 29 per 2 bits; fat: sm_90 `k_transform<1>` REG 30 -> 34, untimed); on the host the per-q small-sieve tables run the same loop. Bit-identical by construction; eqv and devcheck on the same 92M inputs (hash-checked) 0 mismatches, 9 of 9 host mutants, abcheck 36 of 36, 40 timed runs byte-identical. Transform + plattice stage −8.3 to −10.5% (c143 −6.4%); per-q wall −1.0% c135 (every round), −1.3% C148, noise elsewhere; whole-process time by `/usr/bin/time` first read +0.5 to +4.6%, which was the host's wall-clock steps (CLOCK_REALTIME stepped back ~2.5 s every ~32 s until Kyle fixed the clock 2026-11-11). Rerun on the fixed clock, it follows the per-q wall: C148 −2.2% and c135 −1.4% (per-q wall −2.4% and −1.5%, every round), −0.5 to +0.1% elsewhere. The time outside the band is the same in both builds to 0.03 s. After Kyle's `/code-review`: `bench/xftest.cu` + `make xfcheck` (device == host, in `make check`), `pl_sel3`, stale comments fixed. On the card before the install: xfcheck 0 of 4 failed (9.7M transform inputs, device == host), and all 7 device-only mutants in `work/twin/xfmutants.py` caught. `work/twin/install_card.sh` then gated it: SASS and resources differ only in `k_transform`; abcheck 36/36; the c135 20000-q reference; kill -9 and clean-stop resumes; SNFS-301; make check. It installed it after those passed; `5512830e` is kept as `work/xdbl/bench.installed.154`. Work in `work/twin/` |
| 48 | Row j = 0 can list a composite as a large prime | local GPU | **DONE 2026-11-11, finding 156; fat `bench/bench` `c23282d5` installed 2026-11-11 21:42, Kyle's call** — bucketed primes whose transformed root is projective (row divisor g = p > J) hit only row 0, and `k_transform` gives them an empty walk (its comment and its lost-positions counter both miss j = 0). Trial division at (±1, 0) never sees them, and `mz_split` writes the product of two of them as one prime because it is below lim². c135: 3 such relations in 38.2M unique (q 1.5M-9.3M), each written twice (row 0 gives at most 1 relation per q: 12 in ~530K q). CADO `dup2` aborts on them; msieve not checked. Fix: `k_intersect_compact` drops row 0 (≤ 1 relation per q); cofcheck's new row-0 case (`oracle/c135.job`, q 1866083) requires `--check-relations` to pass. Second pass after a code review: J > bkthresh refused for relation- or candidate-producing runs (rows p, 2p, ... have the same gap; no production shape uses it); the dropped points are counted, so the `--other-bits` CADO-comparable count matches dumpcmp again and a q whose only survivors are row 0 is empty rather than fatal; cofcheck pins the row-0 case's cofactoriser and adds a J = 1 case and the J guard. Gated in `work/row0/` (card2.txt, gate.txt). An install also moves the compiler (CUDA 13.4 → 13.5, apt 2026-11-11): same-source A/B byte-identical, per-q wall within noise (mean −0.6 to +0.4% by job). Install gate passed 2026-11-11 20:41 (second pass); installed 21:42, `2c590187` kept as `work/twin/bench.installed.155` |
| 49 | A shorter J, priced as time to a filterable matrix (c135) | local GPU | **DONE 2026-11-11, finding 157; J=4096 stays** — each J sieved until CADO's purge reaches the cado-gpu run's target (excess ≥ 3% of columns after singletons): J=3072 +5.9% process time (+4.9% q-loop), J=2048 +12.7% (+9.7%), for about the same relations (+0.3%, +1.7%) taken to q 12.4M and 15.8M instead of 10.2M. Side result: bench needs at least ~10% more unique relations than las-glas for the same target (41.0M bisected, against las's 37.1M from a run that ended past the target) |
| 50 | Co-residency: confine an L2-bound kernel to part of each SM, with apply beside it | local GPU, `nsys` | **DONE — PART 1 (within-q, finding 160) & PART 2 (across-q boundary, finding 177, fat `bench/bench` `c17f8517` installed 2026-12-01 18:57 alongside row 63, Kyle's call).** Part 1 (`--slab-fill-ahead`, 2026-11-14/15): within a q, each later slab's side-1 fill runs on greatest-priority `st_sfa` beside the previous slab's side-1 apply (+1.02 GB VRAM, default on sm_120 at 384 blocks per 30 SMs = 614 on RTX 5070, −6.2 to −7.2% at I16; off on Ampere/Ada where `--fill-blocks 589824` won, finding 161). **Part 2 (across-q, finding 177, 2026-12-01, zero extra VRAM, `work/r50-qbound/`, `work/r50-port/`):** at `slab == nslab - 2`'s issue point (after issuing `nslab - 1`), pulls `qi + 1` once into `spec_raw`, waits on `S1.ev[2]` on `st_sfa`, runs next-q side-1 `k_transform` into `S1.plat_alt`/`S1.rowrt_alt`/`S1.walk_x` (timed via `sfa_tr0`/`sfa_tr1`), and runs next-q slab-0 side-1 ahead fill into `ws[sv_ws ^ 1]` and `S1.walk_next`; at `slab == nslab - 1`'s `prepare_next_q()`, permutes `S1`'s 4 walk buffers (`pside_rotate_walk_sfa_q`), runs side-0 `k_transform` on `st_sfa` (behind `S0.ev[2]`) so it overlaps side-1 slab-0 apply, and in `td_busy_wait()` builds next-q TD tables on stream 0 after `issue_ahead(0)`. Shipped 614-block default stays optimal. **Quiet 4-round A/B on RTX 5070 (`--no-tuned`, fat `c17f8517` vs fat Row 63 `8f2825bd`, 20/20 I16 wins, byte-identical):** `de222` **−5.70%** (`56.10→52.90`; −6.06% vs `d349829f`), `AS276` **−4.14%** (`92.88→89.03`; −4.36%), `nfs` **−4.03%** (`88.49→84.92`; −4.39%), `c194` **−3.97%** (`90.19→86.61`; −4.55%), `snfs301` **−3.53%** (`97.06→93.64`; −3.71%), `c135` neutral. All gates passed (`make check`, `abcheck.sh` 36/36, `tunedgate.sh` 48/48, `PIPE_TEST_OVF_EVERY=5` auto/join/td, slabbed `BN_LIMBS=4` `skipcheck`, mid-band `SIGINT` stop 39/80 q + resume). A third `/code-review xhigh` (2026-12-01 evening) found 8 nits, no bugs. All are fixed in host code, comments and docs: one `pipe_side_transform` helper, watchdog naming and error attribution on the across-q trigger, and the banner and `--help`. The rebuilt `137b4cfe` passed 10/10 gates, with device SASS identical to `c17f8517` (finding 177 §3). It is not installed. |
| 51 | The sieve region's shape: a J cap per special-q by lattice shape (CADO's `-adjust-strategy 0`), or cut corners | relation files only | **measured 2026-11-09 and 2026-11-13, small; closed** — `work/jshape/`. The J cap was first priced on 2026-11-09 (`jshape.txt`, before finding 157's runs): at c135 a cap by the reduced basis' length ratio keeps about 2 points more relations than a uniform J cut of the same area (88% of the area: 96.1% against 94.4%), and at the NFS@Home I16 job every basis ratio is 1.01-1.09, so a cap removes nothing. Added 2026-11-13 on finding 157's J=4096 relations (`c135.txt`, units at q 1.7M and 9.5M, which agree): relations crowd the origin in every lattice, the lowest eighth of rows by the central eighth of columns at 5.8-6.0x the mean density and the top eighth of rows at 0.43-0.51x; yet the best region of any shape, chosen per lattice shape from the measured density, also keeps only about 2 points more than the uniform cut (90% of the area: 97.1% against 95.2%; for 95% of the relations, 85% of the area against 89.5%). Finding 157 priced the uniform cut at +5.9% at 75% of the area, so no shape turns that into a gain worth building |
| 52 | An exact second probe on side 0's fill gate | local GPU; then the 5060 or another rental | **TESTED 2026-11-27 on RTX 5070, NEGATIVE (finding 163), not ported (`work/row52-gate2/`).** Prototype (`fill_gate_drops` templated second check into `S1.survbits`) passed 4/4 byte-identity checks (`c135`, `de222b73`, `nfs`, `snfs301`) and cut `side-0 record scan` nearly in half (`de222b73` 1.310 → 0.698 ms/q, `nfs` 0.785 → 0.485 ms/q), but random 2nd probes into the 64 MB unfolded bitmap thrash L2 and slow fill by more than the saved record stores: on `de222b73` (3 rounds, `--slab-fill-ahead` on), `s3x` (82.31 ms/q, fill 26.83) lost to both `s3` (81.38, fill 23.98) and tuned `s2` (76.94, fill 21.17), with `s2x` 82.91, `s4x` 87.98, and `s0` 102.02; on `nfs.job`, `s3x` (118.99, fill 29.83) barely edged `s3` (120.43, fill 28.19) and lost to `s2` (118.28, fill 27.05). Left unported; only a small-L2 card like the 5060 (where `s2` lost) or GPT's 1-byte/64-pos lone-survivor fold (which avoids the 2nd probe on lone-survivor groups) would reopen it |
| 53 | Side 0's apply at side-1 survivors only, a block per row or two | local GPU, `ncu` first | **DONE, PORTED & GATED 2026-11-26/27 (finding 164; fat `bench/bench` `c3fc9b5a` installed 2026-11-27 20:01, Kyle's call).** HEAD `ncu` stage profile (`work/applyprof-20261126/`) showed side 0 is 39.8% (`nfs`), 46.0% (`snfs301`), and 47.1% (`de222b73`) of `k_apply`, with >90% in stages row-wide sparse eliminates or shrinks 4–8× (bucket adds only 1.1–1.8%). 7-job per-row survivor census (`work/row53-census/summary.txt`) pinned the sparse capacities: 2-row `MAX_NS=3072` (31,456 B static SMEM, 0.000–0.002% overflow on GNFS) and 1-row `MAX_NS=5632` (32,160 B static SMEM, ~0.04–0.4% overflow on SNFS deg-6), both 3 blocks/SM at 40 regs with zero-host-sync dense overflow fallback (`k_apply_ovf_dense`). Isolated prototype (`work/row53-sparse/`, RTX 5070, sm_120 defaults w/ `--slab-fill-ahead`): **18/18 byte-identical** across all 8 benchmark jobs (`c135`, `C148`, `c183`, `nfs`, `c194`, `snfs301`, `de222b73`, `c1147`), winning on **all 8 jobs** — `nfs` −12.8% (117.57 → 102.55 ms/q), `c194` −11.7% (126.93 → 112.14), `snfs301` −10.6% (126.17 → 112.79), `C148` −8.7% (9.73 → 8.88), `de222b73` −7.5% (80.76 → 74.72), `c183` −7.0% (33.64 → 31.30), `c1147` −6.0% (173.69 → 163.20), `c135` −3.8% (2.61 → 2.51). Ported into `bench/` (`bench.h`, `tuned.h`, `tuned.c`, `tunedtest.c`, `bench_main.cu`, `bench_kernels.cu`, `pipeline.cuh`, `cofcheck.sh`, `fillcheck.sh`) as `--sparse-apply` (default on for `sm_86` Ampere, `sm_89` Ada, and `sm_120` Blackwell via `tuned_card_defaults` where `--norm-gate` is on and shape fits: `logI` 12..16, `region` 6..`logI`, `--apply-threads 512`; opt-in elsewhere until timed on Turing/Hopper/A100; **`logI` 17 added 2026-12-31 by row 87's chunking, see finding 196**) and `--sparse-apply-rows 0\|1\|2` (`0` = auto per-slab-index density selector from side 1's per-row survivor mean: ≤ 750/row & even rows → 2-row, ≤ 4200/row or cold start → 1-row, > 4200/row → dense). **Ada confirmation (2026-11-27, rented RTX 4080 SUPER, `sm_89`, 80 SMs, `dfc21ba1`, 4 rounds, byte-identical):** `de222b73` 79.085 ms/q default → **−9.79%** (`SP` auto), **−9.81%** (`SP1`), **−11.11%** (`SP+W2048`), **−15.05%** (`SP+G1`); `c194` 137.225 ms/q default → **−11.57%** (`SP` auto), **−12.09%** (`SP1`), **−11.54%** (`SP2`), **−12.50%** (`SP+W2048`), 4/4 rounds on every arm; `sm_89` promoted to default on. **Ampere confirmation (2026-11-27, rented RTX 3060, `sm_86`, 28 SMs, `dfc21ba1-dirty`, 4 rounds, byte-identical, spreads 0.19%/0.44%):** `de222b73` 337.830 ms/q default (`--fill-blocks 589824`) → **−4.98%** (`SP` auto), **−5.00%** (`SP1`), **−2.00%** (`SP2`), **−4.93%** (`SP+W256`), **−4.81%** (`SP+W2048`), **−6.87%** (`SP+G1`); `c194` 549.430 ms/q default → **−7.14%** (`SP` auto), **−6.61%** (`SP1`), **−7.25%** (`SP2`), **−7.18%** (`SP+W256`), **−6.74%** (`SP+W2048`), 4/4 rounds on every arm; `sm_86` promoted to default on. CR fixes applied and **all full gates passed on fat `GPU_ARCH=all` build** (`work/port5356/`): `make check` (including `cofcheck.sh` with odd-start 2-row and 217/512 mixed overflow fallback), `fillcheck.sh` 125/125, `abcheck.sh` 36/36 against installed `4b3b2cfb`, `tunedgate.sh` 48/48, `qhcheck.sh` 11/11 (0 memcheck errors), and `PIPE_TEST_SPARSE_MAX_NS=40` pricing build byte-identical |
| 54 | Does the order of primes in flight explain the fill grid? Then a persistent, counter-fed grid | the 5080, an Ada or Ampere card | **TESTED & CLOSED 2026-12-01 (finding 178, `bench/ab_r62.sh` at commit `27f433a`, copy in `work/ab_r62/`, on RTX 3060 `sm_86` and RTX 4080 SUPER `sm_89`, 4 rounds rotated, 64/64 rels byte-identical): prime-order hypothesis falsified, counter-fed grid loses on all three architectures; keep shipped defaults.** With `p < 500K` pinned and the rest bijectively permuted in 4-block (128-prime) tiles (`perm`, `589824 × 32`), `perm` retained 94% of `g589824`'s wall gain on the 3 MB-L2 RTX 3060 (`c194` −21.62% vs −22.89%, `de222b73` −20.79% vs −22.07%; ascending order worth only ~1.65% wall / ~5.5% fill) and **beat** `g589824` in 8/8 rounds on the 64 MB-L2 RTX 4080 SUPER (`c194` `108.72` vs `109.76`, −0.95% wall / −1.93% fill; `de222b73` `65.15` vs `65.45`, −0.46% wall; `nsys` s1 fill `9.84` vs `10.07 ms/slab`). Dynamic counter-fed `ctr` (`4608 × 32`, `chunk = 8` blks) recovered 60–80% of `g4608`'s static straggler penalty (`c194` fill −23.3% 3060 / −9.7% 4080S) but trailed shipped `g589824` on every job (+10.1–10.7% wall on 3060, +2.5–3.3% on 4080S; also regressed Blackwell in `work/r63-tail/`). Real mechanism: eliminating `g4608`'s static straggler tail + hardware 1-warp-per-CTA scheduling. **Side discovery on 3060:** `g589824`'s zero-tail 589K CTAs starve equal-priority `TD` on stream 0 (`apply` drops `108.9→72.5` while `wall−(fill+apply)` jumps `31.6→94.5 ms/q` on `c194`; no starvation on 80-SM 4080S at `9.6 ms/q`); giving `TD` a higher-priority stream than `st_sv` is a separate Ampere/low-SM lead |
| 55 | Side 1's fill for its smaller bucketed primes, staged in shared memory | local GPU: a census, then a lab kernel | **MEASURED AND CLOSED 2026-11-27 (finding 166): stopped at the lab gate; do not build (`work/row55-fillstage/`).** Exact per-octave census & ceiling timings on RTX 5070 (`nfs.job`, `de222b73`, I16 slab 1, post `--sieve-skip 2 --fill-skip57 --row-cap`): `[64K, 512K)` carries 30.4–30.8% of records, `[64K, 1M)` 39.5–40.1%, `[64K, 4M)` 56.3–57.2%, `[64K, 16M)` 71.7–72.9%. Key trap uncovered: measured standalone, `[64K, 512K)` takes 2.79 ms in `k_fill_atomic` because of the `p = 65539` single-thread tail, but inside full `4608×32` fill (7.42–7.58 ms/slab `nfs`, 7.16–7.30 ms/slab `de222`) that tail is hidden and `[64K, 512K)`'s true marginal cost is only 1.56 / 1.39 ms/slab (~27.2 µs/Mrec, ~0.48 ms/octave). Six output-identical SMEM-staged architectures verified 100% exact (counts, bucket multiset hashes, 64-bit `walk_next`): flat 1-pass/2-pass collect+sort (`V1A/V1B/V2A/V2B`) lost badly (0.33–1.40× standalone, +6.6% to +159% slower on full `4608×32` from >48 KB SMEM occupancy cliffs, `s_tot` contention, and `plat[k]` re-reads across 128 windows); warp-independent `V4_WARP` (`K≥2`) spilled registers (0.19–0.56×); the best kernel, register-resident `K=1` row-band-split direct 2D SMEM buckets with parallel global reserve and 8-lane 32B-sector flush (`V3P_BAND`), reached 1.98× / 1.92× / 1.80× pure staging speedup over an identical unstaged band-split control on `[64K, 128K)` / `[128K, 256K)` / `[256K, 512K)` (0.320 / 0.408 / 0.471 ms, 1.25 ms combined vs 1.39–1.56 ms marginal → only **−0.15 to −0.29 ms/slab, −2.1% to −3.8% of side-1 fill, < 1% of wall**). Above `512K`, Poisson window-barrier tails (`M0→M1` 0.25 → 0.41–0.65 ms) plus `K≥2` register/`T=1024` 1-block/SM walls drop pure staging to 1.57× (`[512K, 1M)`), 1.23× (`[1M, 2M)`), and 0.97× (`[2M, 4M)`), slower than `k_fill_atomic`'s marginal cost on every octave ≥ 512K. On the `--slab-fill-ahead` `614×32` grid, standalone `[64K, 512K)` + suffix saved −12.1% / −15.1%, but `V3P_BAND` ran unconfined with 13–20 KB SMEM (competing with `k_apply` unlike 0 B-SMEM `614×32`) and `side-1 fill ahead` (12.7–12.9 ms/slab) is already hidden inside `side-1 apply` (13.1–13.8 ms/slab) **MECHANISM RECORDED 2027-01-02 ([finding 203](RESULTS.md#finding-203--a-constraint-map-of-the-five-major-kernels-the-fills-are-memory-bound-and-the-applies-are-compute-bound-which-is-why-overlapping-them-works-and-which-splits-the-optimisation-advice-in-two)):** the 16-slab trace puts **92.6% of `k_fill_atomic`'s time on stream 16, the NON-BINDING stream** (1506.0 ms there vs 120.6 ms on st15), so by finding 199's rule no speedup to it can reach the wall. That is WHY every variant this row and row 67 tried cut the kernel 33-41% and still regressed: the row was right by measurement, and now has the reason. Do not reopen on a fresh profile showing the kernel "hot" -- check its stream first. |
| 56 | The classify SPRP on the PTX products | local GPU | **DONE, PORTED & GATED 2026-11-27 (finding 165; fat `bench/bench` `c3fc9b5a` installed 2026-11-27 20:01, Kyle's call).** Isolated prototype (`work/row56-prp/`) passed 4/4 byte-identity checks + 50,032-case CPU parity (0 mismatches) and won across 4/4 interleaved rounds on small/medium jobs on the RTX 5070: `c135` wall 2.47 → 2.38 ms/q (**−3.75%**, classify 0.231 → 0.128 ms/q, **−44.8%**), `C148` wall 8.99 → 8.76 ms/q (**−2.53%**, classify 1.581 → 1.352, **−14.5%**), `de222b73` classify 15.36 → 14.54 ms/q (−5.3%, wall within noise). Ported into `bench/prp.cuh` (`m_sprp2_mz<3>/<4>` guarded under `__CUDACC__`/`__CUDA_ARCH__`, host fallback updated to match) and `bench/cofac.cuh` (`mz_sprp2<L>`): PTX `mz_mul<3>/<4>`, `mz_dbl_mod` for base-2 steps, top-bit skip, and statically unrolled MSB-shifted `R mod n` (`k_classify` 52 → 50 regs on `sm_120`, 42 regs on `sm_75..89`, 0 B stack / 0 spills; `k_cofac<4,1,1>` unchanged at 128 regs / 384 B stack). Passed all full fat-build GPU gates alongside row 53 (`work/port5356/`). The ECM half of this row is row 58 |
| 57 | Side 1's norm by interpolation: an approximate mode that changes relations | local GPU, `ncu` | **DONE, PORTED, GATED & DEFAULT UNDER `--pipeline` 2026-11-27/28 (finding 167; `--norm interp` default under `--pipeline` when shape fits, `--norm horner` opt-out & harness default; fat `bench/bench` `77e73886` installed 2026-11-28 00:04, Kyle's call).** Isolated lab (`work/row57-norminterp/`, RTX 5070): ceiling (`scratch_const` vs `scratch_horner` on side-1 `k_apply`) is −24.45% (`nfs`), −32.32% (`snfs301`), −31.52% (`de222b73`). V4 (guarded 128-cell FP quadratic, 17 warp knots via `__shfl_sync`, ballot-packed sign/cancel flags, direct `c(u)=CINIT−g(u)` + `__float2int_rn`, span-uniform range guard, Pass-2 deferred exact fallback, incremental tiny-table modulo, single `deg_c<0>` path) captures **56.0% (`nfs`, −13.69%)**, **68.9% (`snfs301`, −22.26%)**, and **83.3% (`de222`, −26.25%)** of ceiling at **40 regs, 3 blocks/SM** (0 B stack/spills on `sm_80/86/89`, 8 B stack / 4+4 B spills on `sm_120`). Q16.16 64-cell piecewise-linear (V3) ran at the same speed with a −1 bias (0.058% vs 0.013%), rejected. **Gate 1 (17.7B cells, `curv_tol=0.25, slope_tol=4.0`):** 99.976–99.987% exact, ±1 on 0.013–0.024% (balanced +1/−1), **0 cells with `\|d\| ≥ 2`**, `max\|d\| = 1`, fallback 0.010–1.333%. **Gate 2 & 3:** **0 lost / 0 gained across >235K relations** on 7 jobs (`AS276`, `snfs301`, `nfs`, `de222b73`, `c135`, `c183`, `c194`), all verified PASS by `--check-relations`. Ported into `bench/` (`bench.h`, `tuned.h`, `tuned.c`, `tunedtest.c`, `bench_kernels.cu`, `pipeline.cuh`, `bench_main.cu`, `ckpt.h`, `ckpttest.c`, `cofcheck.sh`): defaults to `interp` under `--pipeline` on timed architectures (`sm_86`, `sm_89`, `sm_120` via `tuned_card_defaults`) when `norm_interp_shape_ok` holds (falling back to `horner` with a banner note on untimed cards or odd shapes), excludes norm mode from `ckpt.h`'s canonical resume fingerprint while also accepting legacy `0a0ce96`/`77e73886` `norm=interp` hashes on resume (upgrading on the next write) so every checkpoint generation resumes seamlessly, refuses `--norm const` under `--pipeline` and explicit `--norm interp` on unsupported shapes, and keeps `horner` as both `--pipeline` opt-out and standalone harness default. Fat-build 4-round interleaved A/B on top of row 58 (`work/port5758/ab_bench.log`, RTX 5070, `--no-tuned`): **AS276 −5.16% wall** (`113.685 → 107.820 ms/q`, apply −10.54%, 4/4), **nfs −4.97%** (`101.380 → 96.340`, apply −10.28%, 4/4), **de222b73 −4.41%** (`70.695 → 67.580`, apply −11.74%, 4/4), **snfs301 −3.58%** (`120.695 → 116.380`, apply −11.66%, 4/4); **c135 −1.45%** (`work/row57-norminterp/gate3_results.txt`, 4/4). **Ada (`sm_89`) & Ampere (`sm_86`) confirmation (2026-11-27, 4 interleaved rounds, `--no-tuned`, 100% byte-identical rels):** RTX 4080 SUPER `c194` **−3.03%** (`120.31 → 116.67`, apply −7.94%, 4/4) & `de222b73` **−0.54%** (`70.31 → 69.92`, 4/4; BW-hidden at 80 SMs / 9.2 GB/s/SM); RTX 3060 `de222b73` **−3.26%** (`318.42 → 308.03`, apply −18.11%, 4/4) & `c194` **−4.30%** (`507.16 → 485.36`, apply −19.91%, 4/4). **Post-default fat gates (`work/port57-default/`, `77e73886`):** `make check` (`cofcheck.sh` 115/115 incl. default, explicit `--norm horner`, shape fallback, refusals), `fillcheck.sh` 125/125, `qhcheck.sh` 14/14 (0 memcheck errors), `abcheck.sh` 36/36 under `--norm horner` and 7/7 `cof`/`stop` (497,913 rels) byte-identical under default `--norm interp` vs `c3fc9b5a` |
| 58 | ECM: an affine curve constant, PRAC chains, stage 2 at D = 60 | local GPU, AS276 first | **DONE, PORTED & GATED 2026-11-27 (finding 168; universal drop-in; fat `bench/bench` `c3fc9b5a` installed 2026-11-27 20:01, Kyle's call).** Isolated lab (`work/row58-ecm/`, V1–V4 on real `AS276` `L=4`, `snfs301` `L=4`, `L2049` alg/rat `L=3` candidate batches, RTX 5070) tested each piece independently: **(a) Affine `A24 = an·ad⁻¹`** via `CF_NOINLINE` flat-loop binary extended GCD (`mz_div_mod_mont`) using branchless PTX `mz_half_mod<3>/<4>` and `mz_sub_fast<3>/<4>` (`1 inv = 179 mz_muls` at `L=4`, `x_dbl` 6 → 5 muls): **−5.09% to −7.47%** (`L=4`/`L=3` 3LP), −2.14% (`L=3` 2LP). **(b) Host-precomputed PRAC Stage-1 Lucas chains** (inlined `CF_FN x_prac_run`, no `PRAC_R1` so only 3 live points `A,B,C`, 6,286 → 5,514 muls/curve at `B1=400`; `PRAC_R1` adds local-mem spills; `CF_NOINLINE` or pointer-taking variants regressed +5–8%). **(c) Stage 2 at `D = 60`** (`8` baby residues `{1,7,11,13,17,19,23,29}` in bank-conflict-free striped SMEM `24 KB` at `L=3` / `32 KB` at `L=4`, 15-op differential baby chain + `60Q` built once before replay, peeled shared denominator, `x_mul_pair`, unrolled `k` loop, `uint8_t` masks, full `B1 ≥ 30` domain preserved). Combined lab kernel speedup: **−17.87% (`AS276`)**, **−20.27% (`snfs301`)**, **−19.36% (`L2049` alg)**, **−12.09% (`L2049` rat)**, `BAD=0` across all batches. Not adopted: `D = 120` (regressed `L2049` rat from −12.1% to −8.1% and needs `uint16_t` masks / `B1 ≥ 60`), `bz = 1` normalization (−0.5% `L=4`, +1.6% `L=3`), dedicated `mz_sqr` (bit-exact, flat −0.3%..+1.0% at 128-reg cap). Ported into `bench/` (`cofac_arith.cuh`, `cofac.cuh`, `multest.cu`, `cofcheck.sh`). Fat `GPU_ARCH=all CF_LMAX=4` `-Xptxas -v`: `k_cofac<3,1,1>` 128 regs / 24,576 B SMEM / 288–368 B stack; `k_cofac<4,1,1>` 128 regs / 32,768 B SMEM / 400–432 B stack; `x_mul_pair` / `mz_div_mod_mont` / `mz_ecm_stage2_pass` 0 B stack across `sm_75..120`. **6-arch `aliascheck.py --selftest` (`compute_75..120`):** 0 shared, 24/24 templates matched & mutants caught. **All full gates passed (`work/port5758/`):** `make check` (`multest` 34/34 covering `mz_half_mod` & `mz_sub_fast`, `xftest` 4/4, `cofcheck.sh` 109/109 incl. 3-vs-4-limb ECM identity & 4 `--norm interp` tests), `fillcheck.sh` 125/125, `tunedgate.sh` 48/48, `qhcheck.sh` 14/14 (0 memcheck errors), `abcheck.sh` vs pre-change binary **29/29 `sb`/`cand` + 7/7 `cof`/`stop` (497,913 rels) byte-identical**. **End-to-end 4-round interleaved A/B (RTX 5070, `--no-tuned`, `work/port5758/ab_bench.log`):** **AS276 −2.85% wall** (alg queue `16.5→13.1 ms/q`, **−20.6%**; rat −16.7%; 4/4; **−7.86%** w/ `--norm interp`), **snfs301 −3.31% wall** (alg `14.1→11.2`, **−20.6%**; rat −19.4%; 4/4; **−6.77%** w/ interp), **de222b73 −2.52% wall** (alg `5.8→4.6`, **−20.7%**; rat −17.6%; 4/4; **−6.81%** w/ interp), **nfs −1.35% wall** (alg/rat −16.7%; 4/4; **−6.25%** w/ interp). **Ada & Ampere confirmation (2026-11-27, 4 interleaved rounds vs `dfc21ba --sparse-apply`, `--no-tuned`, zero regressions):** RTX 4080 SUPER (`sm_89`) `de222b73` **−1.24%** (rat −14.9%, alg −16.2%, 4/4; −1.78% w/ interp) & `c194` **−1.00%** (rat −15.5%, alg −17.5%, 4/4, byte-identical; −4.00% w/ interp); RTX 3060 (`sm_86`) `de222b73` **−0.76%** (rat −15.8%, alg −18.2%, 4/4; −4.00% w/ interp) & `c194` **−0.53%** (rat −14.9%, alg −17.8%, 4/4, byte-identical; −4.81% w/ interp); universal default confirmed |
| 59 | Skip a band of small moduli in the sieve: a second relation-changing candidate | local GPU | **DEFERRED for C152 and SNFS-196, 2026-12-18** ([finding 192](RESULTS.md#finding-192--c152-and-snfs-196-filtering-studies)). The [C152](C152_STUDY.md#small-prime-skip-replays) and [SNFS-196](SNFS196_STUDY.md#g-replay-with-and-without-small-prime-skipping) replays isolated small-prime skipping within `las-glas` on three bands each. Time per raw relation fell 16.2–17.3% on C152 and rose 1.8–2.5% on SNFS-196. Both campaigns compared complete sievers for filtering. Neither measured a native `cuda-sieve` skip or built a full skip-off G matrix. **Original proposal, 2026-11-26** by GPT, under Kyle's call in row 57. Skip the sieve updates for a band of small moduli above the folded and tabled ones (`--tiny-fold`, `--tiny-table`), and raise the survivor bound by their expected contribution, as CADO's `GLAS_SKIP_BOUND` does; trial division stays exact. CADO's p < 96 skip is worth 1.27x per raw relation to it at I16 and 1.13x at c135 (finding 124), but at I13 it lost a quarter of the relations per q, mostly marginal ones with two large primes (finding 107). Our small sieve has become much cheaper since that comparison (findings 101-102, 129, 131, 145), so the gain will be smaller; **post-row-57 `ncu` (finding 169, `work/profile-20261128/`, 2026-11-28)** puts side 1's `block + warp` tiers at 24.9% of samples (32.5% inst) on `nfs` and 15.8% (17.9% inst) on `de222b73`. Expect it to change relations more than row 57 (Gemini): a skipped band adds its whole contribution's spread to every cell's sum, about 2.5 bits for 11-31 and 3.6 for 11-96 on a one-root side (each prime's log2 p with chance 1/p), where a guarded interpolation should move few cells by even a unit. Sweep the cutoff and price it as row 57: lost and gained relations, then time to the same purge excess. It gives interpolation a measured alternative. **Parked 2026-11-30 behind row 62 and a `--slab-fill-ahead` grid re-sweep:** side 1's apply runs paired with the ahead fill, and in finding 169's trace the fill is the longer of the two (de222b73: apply 8.5 ms, ahead fill 12.0 ms, overrunning into side 0's fill), so a cheaper apply shortens the wall only once the pair is rebalanced. The re-sweep (2026-12-01, finding 171) did not rebalance it: 614 stays best on the J 32768 jobs (every other grid 0.7-6% slower, off 6-9%), with 768 ~1.2% better on de222b73 only, so a cheaper apply's effect on the wall has to be measured directly. |
| 60 | `k_td` small-prime scan redesign (partitioned odd-`m` Granlund-Montgomery fast test + register/occupancy lift) | local GPU | **DONE, PORTED & GATED 2026-11-28/29 (finding 170; universal output-identical; fat `bench/bench` `c3e60dbd` installed alongside row 61, commit `fd8094f`).** `td_fill_small` partitions odd `g == 1` (`3 <= m <= 2^30`, `~99.95%` of entries) into 16-byte `uint4 {rt, neg_cst, inv_m, 0xFFFFFFFFu/m}` for exact Granlund–Montgomery divisibility (`slab_td_jmax` guarantees `u < 3·2^30 < 2^32`); `k_tdsmall_advance` updates `sm_fast[t].y` across slabs and `k_td_record_warp` reuses `sm_fast` in 8 KB SMEM (`1.31–1.55×` faster on Blackwell, `4.6–5.4×` on Ada). Decouples 100%-occ scan (`34–40` regs, `0 B` stack/spills, `8 KB` SMEM; wave-aware 3-tier dispatch: `< 0.40` waves `k_td_scan_subwarp_2x<8>`, `0.40–1.15` `k_td_scan_1x`, `>= 1.15` `k_td_scan_2x`) from `k_td_norm_and_div` (`80` regs, `0` spills, `TD_SMHIT_K = 24` with exact inline overflow fallback verified under `-DTD_SMHIT_K=2`). `nsys` actual TD time dropped **3.0–3.15×** (`de222` `~11.5→3.82 ms/q`, `snfs301` `10.05→3.19 ms/q`). **4-round interleaved A/B (RTX 5070, `--no-tuned`, vs `77e73886`):** `c135` **−5.76%**, `de222` **−9.17%**, `nfs` **−3.57%**, `snfs301` **−5.27%**, `AS276` **−4.72%** (20/20 wins, 100% byte-identical). **Ada (`sm_89`) & Ampere (`sm_86`) combined Row 60+61 confirmation (2026-11-29, 4 interleaved rounds, `--no-tuned`, `0a0ce96 + --norm interp` vs `fd8094f` default, 24/24 wins, 100% byte-identical):** RTX 4080 SUPER `de222b73` **−4.63%** (`69.76→66.53`, `rec 4.6×`), `c194` **−3.70%** (`116.47→112.16`, `rec 5.4×`), `c135` **−5.69%** (`2.29→2.16`); RTX 3060 `de222b73` **−4.13%** (`307.79→295.08`, `td 114.49→57.73`, **1.98×**), `c194` **−3.67%** (`485.11→467.29`, `td 91.00→58.14`, **1.57×**), `c135` **−3.02%** (`4.96→4.81`). All fat gates passed (`make check`, `tunedgate.sh` 48/48 on `334603cc`, `abcheck.sh` 36/36 vs `77e73886`) |
| 61 | `k_apply_sparse` Phase 2 thread-tier load imbalance (34–43% `__syncthreads()` barrier stall) | local GPU | **DONE, PORTED & GATED 2026-11-28/29 (finding 170; universal output-identical; fat `bench/bench` `c3e60dbd` installed alongside row 60, commit `fd8094f`).** Unions `s_pos`/`s_sum` (in-place 1-surv/thread Phase 1) to fit exact per-word `s_rank[NROWS * 2048]` (`sparse_add` drops 3 conditional SMEM loads/popcs) while raising `MAX_NS` to `9728` (1-row, `32,160 B`, cutting dense overflow `10,109→4,154` on `de222` and `10,924→3,079` on `snfs301`) / `3328` (2-row, `31,968 B`, 3 blk/SM); Phase 4 walks `s_gate[w]` directly with `s_rank[w]` (0 `atomicOr`, −2 barriers); Phase 2 raises warp cut to `I >> 6` (`1024` at `I16`, clamped to `SS_WARP_CUT_MAX`) with batched serpentine warp tier + static stripe-0-reversed thread tier (`((15 - warp) << 5) \| lane`, 0 atomics, 0 B stack/spills on all 8 instances). `ncu` SM-cycles: `de222` **−21.0%** (`SM 72→85%`, `IPC 2.87→3.34`), `nfs` **−20.3%** (`SM 61→83%`, `IPC 2.40→3.23`). **Incremental 4-round A/B on top of Row 60 (RTX 5070, `--no-tuned`):** `c135` **−1.81%** (combined **−7.46%**), `de222` **−2.21%** (combined **−11.18%** / −7.66 ms/q), `nfs` **−0.73%** (combined **−4.28%**), `snfs301` **−2.86%** (combined **−7.98%** / −9.36 ms/q), `AS276` **−0.30%** (combined **−5.01%**); **Ada & Ampere confirmation (2026-11-29, combined w/ Row 60, 24/24 wins, 100% byte-identical):** RTX 4080 SUPER `c194` `app 42.52→40.75` (`−1.77 ms/q`), RTX 3060 `de222b73` `app 44.85→37.64` (**−16.1%**), `c194` `app 80.72→74.11` (**−8.2%**); zero regressions, `abcheck.sh` 36/36 byte-identical |
| 62 | `k_cofac`: lanes idle in the curve arithmetic, and late rounds that cannot fill the card. A flat one-curve-per-pass loop, record refill, and an 8-lane kernel for the late rounds | local GPU: `ncu` of `bench --cofac` on a saved batch, then a lab | **(a)+(b)+(c) DONE, PORTED, GATED, INSTALLED & CONFIRMED ON ALL 3 ARCHS 2026-12-01 (findings 173-175, 178: `k_cofac_ecm` with refill and late-round lane groups; fat `ecaf13b3`, committed `25cc8a4`, installed `d349829f`; confirmed 4/4 rounds byte-identical on RTX 3060 `AS276 −1.75%, c194 −1.13%, de222b73 −1.47%, c135 −0.89%` [queues −34 to −41%] and RTX 4080 SUPER `AS276 −2.96%, c194 −2.16%, de222b73 −2.93%, c135 −3.39%` [queues −39 to −57%]; temporary `bench/ab_r62.sh` deleted, kept in commit `27f433a` and `work/ab_r62/ab_r62.sh`).** Proposed 2026-11-30 (Claude's review of finding 169, then two Gemini passes; Gemini ran the curve census; row 38 reopened into this row). **Why:** the flush runs with nothing beside it. In finding 169's `nsys` traces every `k_cofac` launch has 0% overlap: the host blocks in `cofq_flush`, and the next unit's sieve has already finished or is not yet issued (de222b73's mid-band flush: 218 ms, the card otherwise empty). ECM has not changed since, so against finding 170's walls the flush is 4.6% of the wall at c135, 14.0% de222b73, 5.2% nfs, 12.6% SNFS-301 and 15.4% AS276. **Idle lanes:** `ncu` on `k_cofac<4,1,1>` (AS276, `work/profile-20261128/ncu_as276_cofac_L4.ncu-repz`) has 9.3 of 32 lanes active, issue slots 26% busy and L2 at 6%. Split by source line over the SASS rows (98% of executed instructions), 95.1% of warp instructions are straight-line curve arithmetic (Montgomery products, the PRAC chain, stage 2) at a uniform 10.0 lanes; the divergent code (binary gcd, the inverse) is 4.9% at 3.6-6.5 lanes, and lifting it to 10 lanes changes nothing. So about 22 lanes of every warp are not in a curve at all: their record is finished, they wait at another pass of `mz_split`'s `while (sp)` / `for (cv)` (parked), or the warp has split and runs its parts separately (fractured). Gemini's census of the same run (19,056 algebraic records, 596 warps) matches `ncu`'s thread instructions within 0.3% but predicts ~6,900 warp-curves under a per-pass lockstep model against ~11,500 measured, so lanes lose lockstep more than that model allows. Caveat: that `ncu` run was a 6-q band (23,717 records), so its launch was under one wave. **Late rounds:** the rounds with too few live records to fill the card (by Gemini's count, the algebraic side's rounds 3-4 and the rational side's rounds 2-4) are 29.8% of de222b73's ECM time over both flushes, 26.8% nfs, 18.2% AS276, 17.3% SNFS-301 and 28.6% c135 (e.g. AS276's algebraic rounds 3 and 4: 36.8 + 32.3 ms). They are latency-bound: a few warps run their curves one after another while the card idles, and refill cannot help there. **Plan:** (1) *Calibrate on the production kernel*: `ncu` of `bench --cofac work/row58-ecm/as276_cands.raw` (90,436 records; `--cofac` runs the same `cf_run_rounds` as the inline flush, where `ecm_lab_v4.cu` has its own `k_cofac_v4`), round 1 at a full chunk, plus a warp-leader probe at curve entry in a `work/` copy (warp-curves and `__popc(__activemask())`), to split the missing lanes into finished, parked and fractured. Mostly fractured points to a reconvergence fix (`__syncwarp` on the pass's ballot mask) before any restructure, parked to (a), finished to (b). (2) *Lab* in `work/row58-ecm/`: (a) one curve per pass for every live lane, with the bookkeeping (divexact, the stack, prime by size, the SPRP) between passes; (b) (a) plus refill: a lane whose record is done takes the next index from an atomic counter at a pass boundary, on a grid sized to the card (which also removes round 1's three-wave tail); (c) the late-round kernel: when a round's live count is at most `nsm * 64` (2 blocks of 256 per SM, divided by 8: 3,072 on the 5070, 1,792 on a 3060, 5,376 on the 5080), 8 lanes per record run 8 consecutive curves together, commit the lowest that found a factor (`__ballot_sync` + `__ffs`, the factor broadcast by `__shfl_sync`), and go on to the next pass. Gemini's census puts (a) at 1.17-1.32x and (b) at 1.25-1.62x on round 1 of the 3LP sides and 1.11x on a 2LP rational side; since its model undercounts the lost lanes, read these as floors. Gemini estimates (c) at about 4-5x on its launches. (3) *Port (c) first*, as its own kernel launched every round: each of the two kernels reads the live count `*njp` on the device and exits when the round is not its own, so there is no host sync and no subwarp state in the main kernel's registers. Then (a)/(b) in `k_cofac`, held at 128 registers and 2 blocks per SM (`__launch_bounds__(256, 2)`, finding 97's cliff); check `-Xptxas -v` before timing. **Exactness:** each record's curves (sigma `c0*1000 + cv + 6`), stack order and stopping rule are unchanged, and results are stored by record index, so relations are byte-identical by construction. In (c), `acc` must sum only the curves up to the committed one so that `iters[t]` matches, and a budget that is not a multiple of 8 takes groups of min(budget, 8). **Expected:** (c) alone about −3.3% de222b73, −2.2% AS276, −1.7% SNFS-301, −1.1% nfs, −1.0% c135 (more if c135's first round is also under a wave); with (b) at the census floor, about −5 to −6% on de222b73, AS276 and SNFS-301 and −2.3% on nfs. **Gates:** `cofcheck.sh` (3- vs 4-limb ECM identity), `multest`, `abcheck.sh` including the 7 `cof`/`stop` cases byte-identical, kill -9 and clean-stop resumes; then an Ada and Ampere A/B. **Order:** ahead of row 50's q boundary and row 59. The asynchronous flush (finding 143's option b) stays parked: an ECM block needs 32K registers, `k_apply` holds ~61K of 64K, and a full-grid fill holds all 24 block slots per SM on sm_120, so hiding the flush needs the fills confined; revisit once this row has shrunk it. **Step 1 run 2026-12-01 (finding 172, `work/row62-cal/`):** on the production kernel (`bench --cofac`, the saved AS276 batch, a 72,981-record round-1 launch of three waves) the 4-limb curve arithmetic still runs at 10 of 32 lanes (95% of instructions; the "under one wave" caveat is gone), and on the 3-limb rational side 16% of instructions are the binary gcd at 2.75 lanes (a branch-free fixed-length `mz_gcd` is a separate exact lead). The lane probe turned out to be a fix: bisected, **one leader-only global `atomicAdd` plus `__syncwarp` at each curve's entry** (hook 3) cuts the 4-limb algebraic queue 38-40%, while a plain `__syncwarp(__activemask())` is dropped by the compiler and changes nothing. End to end on sm_120, 4/4 rounds each, 16/16 relation files byte-identical: de222b73 **−2.95%**, SNFS-301 **−5.09%**, AS276 **−4.87%**, nfs −0.47%; every 3LP side gains (4-limb −38 to −40%, 3-limb −12 to −16%), 2LP sides do not move. The mechanism is unproven (likely the atomic's latency letting the scheduler re-merge lanes that drifted a curve apart), so hook 3 is the bar for (a), not a port as it stands; (a)'s flat loop should reach it by construction. Ada and Ampere A/B before anything ships. **Step 2 run 2026-12-01 (finding 173, `work/row62-lab/`):** (a) and (b) as one lab kernel, `k_cofac_flat<L, STAGE2, REFILL>` (`lab_patch.py`, chosen at run time by `COF_FLAT`): a per-lane state machine in a warp loop whose every test is a full-mask vote, one curve per pass, records handed out by a per-launch atomic counter under refill. 128 registers in every instance, stack no larger than production's. The first run lost 9-74% of relations (the bookkeeping sat after the fetch vote and was skipped when no lane fetched); the identity check caught it, and the timings were discarded. Fixed: on saved batches the algebraic queue drops 55% (flat) / **63% (refill)** on AS276, 53/61% SNFS-301 and 27/35% on L2049's 3-limb side, against the hook's 42/40/11%. On a 2LP rational side only refill helps (ncu: 12.7 → 16.6 lanes, `k_cofac<3>` 44.1 → 31.0 ms; hook and flat unchanged). End to end on sm_120, 48/48 relation files byte-identical: refill **−7.72% AS276, −7.53% SNFS-301, −4.88% de222b73, −1.83% nfs** (flat −6.06/−5.58/−4.36/−1.34, hook 3 −4.54/−4.73/−3.01/−0.50). Measuring note: `bench --cofac`'s first (rational) queue carries ~60-70 ms of lazy module loading that grows with binary size; time it under `CUDA_MODULE_LOADING=EAGER`. **Port 2026-12-01 (finding 174, `work/row62-port/`):** `k_cofac_ecm<L, STAGE2>` runs every ECM launch (rho keeps `k_cofac`); its votes use the warp's actual lanes, so it does not depend on `--threads` being a multiple of 32; the counter is `cf_work_t::d_next` (the second word of `d_nsel`), cleared per launch; `mz_split` is rho only (its unlaunched ECM path removed after review). Fat build: at most 128 registers on every target, stack no larger than `k_cofac`'s. Gated against the installed `7f799a7e`: abcheck 36/36, c135 20,000 q identical with `--check-relations`, kill -9 and SIGINT/SIGTERM/stop-file resumes identical, SNFS-301 identical, `make check`; after `/code-review xhigh`'s fixes the install candidate is fat `e7fb2fc3`, device SASS identical to the gated build in 798/798 bodies, `make check` and state-triggered kill -9 resumes passed again. End to end, 16/16 relation files identical: **−7.72% AS276, −7.65% SNFS-301, −5.73% de222b73, −1.63% nfs**; the flush falls from 13-14% of the wall to 6-7% on AS276 and SNFS-301. **(c) 2026-12-01 (finding 175, `work/row62c-lab/`, `work/row62c-port/`):** built into `k_cofac_ecm` rather than as a second kernel: each record gets G of 1, 2, 4 or 8 lanes, the largest with live x G within the lanes the card holds resident and G within the curve budget, chosen on the device per slice (no host sync); a group runs curves cv..cv+G-1 together, commits the lowest that split and counts work only up to it, so relations and `iters` are exactly G = 1's (checked at 8, 6, 3 and 1 curves per round). After refill the late rounds were about a fifth of the ECM time (e.g. AS276's 4-limb round 3: 21 records, 15 ms); now 2-7x shorter. Fat `158f9713` (after review fixes `ecaf13b3`, device code identical), at most 128 registers everywhere (stage-2 stack +16 to +64 B), gated against `7f799a7e` (abcheck 36/36, c135 with `--check-relations`, state-triggered kill -9 resumes, stops, SNFS-301, `make check`). End to end, 48/48 relation files identical: **−8.85% AS276, −7.48% SNFS-301, −7.20% de222b73, −2.15% nfs** against the installed binary, (c) alone −0.9 to −1.8% on the 3LP jobs; `ab_r62.sh` adds c194 −3.5%. **Next:** install (Kyle's call, `work/row62c-port/install.sh`), then `bench/ab_r62.sh` (temporary; delete after) on the RTX 4080 SUPER and RTX 3060 once committed |
| 63 | `k_resieve_scatter_coarse`: single-block small-prime tail (22–29% SM idle) and unconditional `primes[k]` streaming | local GPU (`ncu`, lab, port) | **DONE, PORTED, GATED & INSTALLED 2026-12-01 (finding 176; universal output-identical; fat `bench/bench` `c17f8517` installed 2026-12-01 18:57 alongside row 50 part 2, Kyle's call).** Dedicated `k_resieve_scatter_coarse<4, SLABBED>` (`__launch_bounds__(512, 3)`) with single-loop round-robin warp seeding `[0, tot_w)` + dynamic warp work-stealing (`chunk = 4` via `C->d_rs_next`) and lazy `primes[k]` loads inside the survivor-hit branch; non-coarse `k_resieve_scatter` stays unbound for arbitrary `--threads`. `<= 40` regs / `0 B` stack across all 6 archs (`sm_75..120`). `ncu` (`de222` slab 1): duration **−23.7%** (`2.95→2.25 ms`), `SM Active/Elapsed` `71.4%→86.0%`, occ `83.5%→96.9%`. Quiet 4-round A/B (`work/r50-port/ab_combined.sh`, fat `8f2825bd` vs `d349829f`, 20/20 I16 wins, byte-identical): `resieve` **−16.0% to −24.9%** (`de222` `7.43→5.89`, `nfs` `11.87→9.35`, `snfs301` `12.72→9.55`, `AS276` `11.86→9.84`, `c194` `12.34→10.37`), wall −0.19% to −0.61% alone (providing TD headroom under row 50 part 2's shorter sieve chain); `abcheck.sh` 36/36 identical, `make check` passed |
| 64 | Side-0 gated slabbed fill redesign (`k_fill_s0_dyn`), interleaved `uint2` record+index (`U2`), and L2-sized `--fill-gate-shift 2` default | local GPU (`ncu`, `nsys`, lab, port); Ada confirmed, Ampere mixed (2026-12-08 rentals: 4070 SUPER, 3060) | **DONE, PORTED, GATED & INSTALLED 2026-12-02 (finding 179; universal output-identical; fat `bench/bench` `fa03145a` installed 2026-12-02 08:21, Kyle's call; `work/s0-fill/`, `work/s0-port/`).** Three changes: (1) dedicated `k_fill_s0_dyn<INDEX, U2>` (`__launch_bounds__(128, 12)`, 32–40 regs / 0 B stack across `sm_75..120`) with `UNROLL=4` predicated `__ldcg` gate loads, short-circuit Granlund–Montgomery `3/5/7` skip, eager `logp[k]`, early `walk_cur >= xmax` exit, atomic-before-layout emission, and confined 1-wave dynamic warp work-stealing (`chunk=4`, dedicated 4-byte `d_s0_next`, 8 blks/SM on `>= 1536`-thr SMs = 67% occ, leaving 512 thr + 24K regs + 100 KB SMEM/SM free for stream-0 TD co-residency); (2) interleaved `uint2 {rec, fbi}` into `2x` `d_ridx` (`STG.E.64`, read by `k_apply*` via `rec_shift=1` and `k_record_scan_u2`, 20–26 regs / 0 B stack), auto-granted on slabbed gated runs with no row tier, unbounded index, and default `--fill-threads` when free VRAM fits after explicitly reserving `--slab-fill-ahead` (falls back cleanly to 1× `d_ridx` when tight or on mid-band `growfail`); (3) `--fill-gate-shift 2` default on cards with `>= 48 MB` L2 in `tuned_card_defaults` (`TUNED_POLICY` stays 2; `tune.sh` adds `G3` and skips whichever arm matches the card's default). Lab `ncu` (slab 1, 5070): `de222` `7.50→4.99 ms` (**−33.5%**, L2 sectors −20.2%), `nfs` `5.74→4.44 ms` (**−22.6%**). **Quiet 4-round fat A/B on RTX 5070 (`--no-tuned`, `c17f8517` → `fa03145a`, 24/24 byte-identical):** `de222` **−10.98%** (`54.16→48.21`; −9.1% vs r4 `53.01`, lab −9.36%), `snfs301` **−8.74%** (`94.03→85.81`), `c194` **−3.16%** (`86.52→83.78`), `AS276` **−3.31%** (`88.93→85.98`), `nfs` **−2.90%** (`85.08→82.61`), `c135` **−1.92%** (`2.34→2.29`, 3/4). All gates passed: `make check` (`tunedtest` 100/100, `tunecheck.sh` 145/145), `tunedgate.sh` 48/48, `abcheck.sh` 36/36, `fillcheck.sh` 125/125, `qhcheck.sh` 14/14, 8 fallback modes + 8 `compute-sanitizer --tool memcheck` runs (0 errors), `PIPE_RS_TEST_GROW_FAIL=1`, `PIPE_TEST_OVF_EVERY=5`, `PIPE_TEST_SPARSE_MAX_NS=64`, and mid-band `SIGINT` stop/resume (`17+3=20` q, 2,218 rels). **Fourth `/code-review xhigh` (2026-12-02):** 0 correctness bugs, 9 nits fixed (`--fill-s0-dyn` / `--no-fill-s0-dyn` flag + banner/`# fill-s0` runlog + single fill/apply `use_u2` guard; `U2` always requires `2*PIPE_VRAM_MARGIN` + 16 MiB slack above `--slab-fill-ahead` and retries full set at `1x` on any post-`d_ridx` failure; gate-shift-2 card default scoped to `logI <= 16` and `gate <= L2/3`; `FILL_GATE_SHIFT_DEFAULT` in `bench.h` checked by `tunecheck.sh`; `sm_75` `__launch_bounds__(128, 8)` zero warnings; `tunedtest.c` L2 comments). Rebuilt & installed fat `a5a9abfc` 2026-12-02 09:12 (`sm_80..sm_120` SASS identical to `fa03145a`; `make check` [`tunedtest` 102/102, `tunecheck` 146/146], `tunedgate` 48/48, `abcheck` 36/36, 5 CR checks all passed; `work/s0-port/install_cr.sh`). **Ada confirmed 2026-12-08 (rented RTX 4070 SUPER, finding 179 §6):** NEW `c7f737b` beat `--no-fill-s0-dyn` (side 0 on `k_fill_atomic` at the card's 589824) by 0.77-2.44% and `--fill-gate-shift 3` by 0.84-3.89%, NEW faster in 4 of 4 rounds on every job, relations identical; `nsys` on `de222b73` puts side 0's fill kernel at 11.64 ms/q against 13.37 at 589824 and 13.63 at shift 3. **Ampere mixed 2026-12-08 (rented RTX 3060, finding 179 §7):** NEW beat `--no-fill-s0-dyn` by 4.37% on `de222b73` (4/4) but lost 0.90% on `c194` and `AS276` (NEW faster in 0 of 4), relations identical. On those two jobs the side-0 fill is up 9.4-9.9 ms/q. The apply is up 3.4-6.5 ms/q on all three jobs, likely `U2`'s 8-byte record stride on a 3 MB L2, but this is not split: there is no `U2`-only switch and the rental had no `nsys`. Default unchanged. Follow-up (Kyle's go, 2026-12-08): `--fill-u2` / `--no-fill-u2` added (default on, so default output and behaviour are unchanged; uncommitted. Checked on the 5070 in `work/u2flag/`: `--help`, refused outside `--pipeline`, banner and run-log note, c194 10 q relations byte-identical across the default, `--no-fill-u2`, and both flags, and a 1-round real `ab_r64.sh -u` with `nsys`. Full gates not run), and `bench/ab_r64.sh -u` times NEW, NOU2 (`--no-fill-u2`) and NODYN on an Ampere rental, with `nsys` if the host has it. **Result (second 3060 rental, `8ba343b`, finding 179 §8): the guess was wrong.** Without `U2` the apply costs the same. `--no-fill-u2` instead loses 4.3-12.5% (fill +20 to +38 ms/q), and with the same layout `k_fill_s0_dyn` is 5.7-9.8% slower than `k_fill_atomic` at 589824. So `U2` is what keeps the dyn fill level on Ampere. Default stays. ~~Open lead: `U2` records for `k_fill_atomic` on small-L2 cards~~ → row 71: on the 3060 it beat this kernel by 3.9-8.1%, so sm_86 at logI 16 defaults to `k_fill_atomic` + `U2` (88467db); Ada and Blackwell keep `k_fill_s0_dyn`. (Earlier estimate: −5% to −11% on the 3060; note: `--fill-blocks` now affects side 1 only when `--fill-s0-dyn` is on. 2026-12-08: and 589824 is the built-in default on `sm_86`/`sm_89` at logI 16 (`TUNED_CARD_FILL_BLOCKS`, findings 161 and 178), so every Ada/Ampere I16 run lost it on side 0, tuned or not. `bench/ab_r64.sh` (temporary) times OLD `cec862e`, NEW, NEW `--no-fill-s0-dyn` (side 0 back on `k_fill_atomic` at the card's grid) and, where shift 2 is the card's default, NEW `--fill-gate-shift 3`) |
| 65 | Side-1 resieve / TD launch-order investigation and intra-q deferred `E[14]` join (`e14_1`) | local GPU (`nsys`, lab, port) | **DONE, PORTED, GATED & INSTALLED 2026-12-03 (finding 180; universal output-identical; fat `bench/bench` `3f4892a3` installed 2026-12-03 15:11 alongside row 66, Kyle's call; `work/td-order/`, `work/port-hp-e14/`).** Pure launch reordering (`summary + resieve(1)` ahead of `emit`), resieve/fill occupancy caps, `SCAN2_TH=64`, and `QPREP_EARLY` were all falsified on RTX 5070. Instead, deferring `E[14]` sync across intra-q slabs `0..nslab - 2` under `--q-pipeline --td-ahead --cofactor` (`e14_1`, **822/822** device SASS bodies identical to `a5a9abfc` across `sm_75..sm_120`, zero extra VRAM) won **20/20 I16 lab rounds** (`work/td-order/ab_e14_4r.sh`, 24/24 byte-identical): `snfs301` **−1.46%** (`86.32→85.06`), `AS276` **−1.09%** (`86.41→85.47`), `c194` **−1.07%** (`83.49→82.60`), `nfs` **−1.03%** (`82.44→81.59`), `de222` **−0.92%** (`48.16→47.72`), `c135` no-op neutral. Ported into `bench/pipeline.cuh` with single-copy `pipe_td_queue_record`/`pipe_td_e14_join`, deferred `pipe_td_advance_small` for full `nacc > ccap` recovery (`PIPE_TD_TEST_CCAP`) including slab-0 checkpointing after growth flush, exact `hn` and `acc_td` accounting on `TDF_LIST_TRUNCATED`, `COFQ_TEST_HASH` tracking, single-owner `acc_td` timing (`pay_e14()` before `td_start`), updated `etd`-wait ownership comments, post-slab-loop drain, and multi-slab `c194.cc` + `c194.cc.mc` (`compute-sanitizer`) deferred-growth coverage in `bench/qhcheck.sh`. Combined fat A/B (`a5a9abfc` → `3f4892a3`, 36/36 identical) won all 5 I16 jobs (`de222` −1.75%, `snfs301` −1.17% re-check, `c194` −0.99%, `AS276` −1.04%, `nfs` −2.19%); all gates passed (`make check`, `abcheck.sh` 36/36, `tunedgate.sh` 48/48, `fillcheck.sh` 125/125, `qhcheck.sh` 16/16 incl. `c194.cc` & `c194.cc.mc` 0 memcheck errors, 5-slab `c183` SIGINT stop/resume 57+23=80 q identical) |
| 66 | Shared per-q host preparation (`opt4`: shared transforms, scratch reuse, `O(k)` sort, band-invariant precompute, packed H2D, 8-way Montgomery) | local GPU (`nsys`, lab, port) | **DONE, PORTED, GATED & INSTALLED 2026-12-03 (finding 181; universal output-identical; fat `bench/bench` `3f4892a3` installed 2026-12-03 15:11 alongside row 65, Kyle's call; `work/host-prep/`, `work/port-hp-e14/`).** Minimal shared-transform + scratch-reuse (`opt1`) cuts host prep 25–39% (TD tables −70–86%) but barely moves pipelined wall time because `prepare_sides(&spec2.L)` runs before `fill_ahead`. Full `opt4` stack (2-slot `(q, rho)` raw transform cache preserving `FB_ISPOW`, reused scratch + linear `ss_stable_order`, band-invariant `pre_smag`/`td_pre_t`, 256-B packed H2D `14 → 3` calls/q, portable `pl_transform_batch8` with `pl_qinv32`; **822/822** device SASS bodies identical across `sm_75..sm_120`, zero extra VRAM) cuts host prep **3.02×–3.43×** across all sizes and wins pipelined small-job wall time in quiet **lab 4-round A/B** (`work/host-prep/ab_4r.sh`, 32/32 byte-identical): `c135` **−2.21%** (`2.26→2.21`, 4/4; `--no-q-pipeline` **−3.16%**), `c143.i13` **−0.85%** (`3.51→3.49`, 4/4), `c143.i14` **−1.86%** (`3.50→3.43`, 4/4, `nsys` GPU idle `6.05%→3.53%`; `--no-q-pipeline` **−4.21%**), `c183` **−0.44%** (`13.79→13.73`, 3/4 + 1 tie), `nfs`/`de222` neutral wall with **3.4×** lower host CPU (`1.92→0.56 ms/q`). Combined fat A/B (`a5a9abfc` → `3f4892a3`, host load 4.5–8.4, 36/36 identical): **2.8×–3.8×** host speedup across all 9 jobs, `c135` −5.27%, `c135` no-qp −3.29%, `c143.i14` −10.70%, `c183` −0.40%. All gates passed (`make check` incl. `xftest` 5/5 & `fbtest` 11.56M real ideals, `abcheck.sh` 36/36, `tunedgate.sh` 48/48, `fillcheck.sh` 125/125, `qhcheck.sh` 16/16, `--no-smallsieve` identical) |
| 67 | Side-1 slabbed fill redesign (`k_fill_s1_lab`) and ahead-fill grid / phase-shift sweeps | local GPU (`nsys`, lab) | **TESTED & CLOSED NEGATIVE 2026-12-07 (finding 183; do not port; `work/s1-fill/`).** `k_fill_s1_lab<UNROLL, CACHE_MODE, DYN>` (33–38 regs / 0 B stack, GM `3/5/7` skip, `atomicAdd` before single-`/6` `bklay_base_fast`, early `walk_cur >= xmax`, `UNROLL=1\|2\|4` atomic MLP, dynamic warp work-stealing, cache hints, SMEM confinement, `k_sfa_delay`, `S1_AFTER_APPLY`) cut `s1_ah` by **33–41%** (`57→33.5–38.8 ms/q`, ~150 arms 100% byte-identical on `snfs301` & `nfs`), yet every variant lost wall time (+0.6% to +16%) to shipped `k_fill_atomic` (`614×32`): solo full-grid `4608×32` side-1 fill is already L2-request-rate-bound (`30.8→30.5 ms`, −1.1% only); co-resident with `k_apply`, higher per-warp atomic MLP chokes `k_apply`'s LSU/L1/L2 pipes (`apply +4–10 ms/q`); shifting fill behind `S1.ev[3]` saves −14 ms/q on `k_apply` but explodes L2-bound `k_fill_s0_dyn` by +25 ms/q. Confirmed via `nsys` (`u4_614`, zero `s1_ah` overrun) that stream-0 TD bitmap prep still balloons 5×–12× against `k_fill_s0_dyn` alone, validating row 68 **MECHANISM RECORDED 2027-01-02 ([finding 203](RESULTS.md#finding-203--a-constraint-map-of-the-five-major-kernels-the-fills-are-memory-bound-and-the-applies-are-compute-bound-which-is-why-overlapping-them-works-and-which-splits-the-optimisation-advice-in-two)):** the 16-slab trace puts **92.6% of `k_fill_atomic`'s time on stream 16, the NON-BINDING stream** (1506.0 ms there vs 120.6 ms on st15), so by finding 199's rule no speedup to it can reach the wall. That is WHY every variant this row and row 67 tried cut the kernel 33-41% and still regressed: the row was right by measurement, and now has the reason. Do not reopen on a fresh profile showing the kernel "hot" -- check its stream first. |
| 68 | Specialized pipeline `k_intersect_compact` + fused `d_cnt`/`d_sum` + sparse `k_emit_ranked` + `uint4` scan + early `etd` + `--q-pipeline` resieve SMEM cap | local GPU (lab, `nsys`, port) | **DONE, PORTED & GATED 2026-12-08 (finding 184; universal output-identical; fat `bench/bench` `60c95a5a`, archived `work/port-r68/bench.r68.60c95a5a`; `work/isect-prep/`, `work/port-r68/`).** Five changes in `bench/td.cuh`, `bench/bench_kernels.cu`, `bench/pipeline.cuh` (zero extra VRAM, 0 B stack/spills & 0 warnings across `sm_75..sm_120`): (1) `k_intersect_bitmap<SLABBED>` (38/40 regs `sm_120`, 32–36 regs `sm_75..90`, `is_th <= 256`, arch-safe `__launch_bounds__`) drops dead warp scan + coordinate atomics and fuses `C.d_cnt` + `C.d_sum` into the same 64-word warp-tile pass (`−128 MB/slab`); (2) `k_emit_ranked_sum<SLABBED>` scans 1 MB `C.d_sum` instead of 64 MB `d_two` (`−63 MB/slab`); (3) `k_scan_pass1_v4`/`pass3_v4` vectorized `uint4` warp-shuffle exclusive scan (2 barriers vs 16); (4) early `etd` runs side-0 resieve before side-1 resieve and records `two_free` before either side's TD/classify (halving `td_solo` in `nsys`); (5) `--q-pipeline` caps `k_resieve_scatter_coarse` to `2 blk/SM` (`64 KB` SMEM) so `k_apply_sparse` co-resides on every SM (single-queued keeps `3 blk/SM`). Not ported: `no_p1_sync` (regressed 5/6 lab jobs). **All fat gates passed vs `3f4892a3`:** `make check`, `fillcheck.sh` 125/125, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16 (incl. `c194.cc.mc` deferred-E14 memcheck), `abcheck.sh` 36/36 (497,913 rels), and 4-mode `compute-sanitizer memcheck` (incl. `--threads 512`, 0 errors). **Pinned 4-round fat A/B (`3f4892a3` → `60c95a5a`, `--no-tuned`, 100% `[IDENT]`):** `nfs` **−2.88%** (4/4), `snfs301` 4L **−2.86%** (3/4), `AS276` 4L **−2.11%** (3/4), `c194` **−0.86%** (3/4), `nfs --no-q-pipeline` (`nq=16`) **−2.53%** (4/4; `td_dev −12.3%`), `c183` **−2.51%** (2/4), `c135` **−11.73%** (4/4) |
| 69 | Mixed-width 3-limb / 4-limb ECM on 4-limb algebraic sides (`snfs301`, `AS276`) | local GPU (offline replay, port) | **DONE, PORTED & GATED 2026-12-08 (finding 185; universal output-identical; fat `bench/bench` `15dd66cd` on top of Row 68 after `/code-review xhigh`, archived `work/port-r69/bench.r68_69_cr.15dd66cd`; `work/row69-ecm/`, `work/port-r69/`).** Offline replay (`work/row69-ecm/replay_mixed.cu`) verified 100% bit-identity and post-rational-gate `<= 96b` (`L=3`) shares of **79.33%** (`snfs301`, 77.25% of ECM work) and **54.33%** (`AS276`, 50.99% of ECM work), showing naive sequential dispatch loses (`+3.2%` to `+13.0%` on `AS276` due to `G=1` dead zone + doubled tails) while **2-stream SM-co-resident** `L=3`+`L=4` wins cleanly (`−24.4%` to `−27.1%` `snfs301`, `−4.8%` to `−11.6%` `AS276`; `pack+unpack < 0.16 ms`). Ported into `bench/bench.h`, `bench/bench_main.cu`, `bench/pipeline.cuh`, `bench/cofac.cuh`, `bench/gen_chunksim.py`, `bench/cofcheck.sh`: auto-enabled on non-forced 4-limb ECM sides (`mfb > 96`, explicit `--cof-limbs 4` stays uniform 4-limb), 0 B overhead on 3-limb jobs, `k_cofac_ecm<3/4,1>` untouched across `sm_75..sm_120`, 3 helpers (`k_cof_part_{flags3,pack3,unpack3}`) 0 B stack/spills everywhere, `can_cores` (`nbk3 >= 2 && nbk4 >= 2 && blocks >= 2*nsm`) checked before partitioning (falls back directly to uniform 4-limb without scanning/packing when unavailable; graceful OOM fallback in `cf_mix_init` leaving `ready = 0`), adaptive SM-matched 2-stream co-residency (`b3/b4` `2:1` / `1:2` / `1:1`, `max_live = hn4` skips empty chunk slices), bounded per-side/mode schedule reporting, wired into both inline `cofq_flush` (safety valve scales from `peak->slice` and isolates `(side, width)` in `unreachable`, verified by `gen_chunksim.py`) and standalone `--cofac`. **Fifth `/code-review xhigh` (2026-12-08):** 0 correctness bugs in Row 68; 2 important + 4 nits in Row 69 fixed in `15dd66cd` (**846/846** non-`cofq_t` SASS kernel bodies identical to `ee2f296b`). **All fat gates passed (`CF_LMAX=3` build clean):** `make check` (incl. `cofcheck.sh` pipeline + standalone `--cofac` `rels+iters+abort` + `--blocks 1` uniform-4 fallback, and `chunksimcheck` 50,042 + 50,035 checks incl. 4 mixed-width valve assertions), `compute-sanitizer memcheck` (co-resident pipeline, `--blocks 16` uniform-4 fallback, standalone `--cofac`, 0 errors), and `abcheck.sh` vs `3f4892a3` 36/36 identical (497,913 rels). **Pinned 4-round fat A/B (`60c95a5a` → `ee2f296b`, `--no-tuned`, 100% `[IDENT]`):** `--cofac snfs301` **−27.76%** (4/4), `--cofac AS276` **−2.88%** (4/4); full-flush (`nq=36`, `131k` flush, `chunk=73728`) `snfs301` alg **−33.64%** (`4.29→2.85`, 4/4) / wall **−2.37%** (`83.44→81.47`, 4/4), `AS276` alg **−15.37%** (`5.07→4.29`, 4/4) / wall **−3.45%** (`86.62→83.64`, 4/4; `−0.78 ms/q ≈ −0.9%` deterministic ECM saving), `nfs` 3L control neutral (`−0.76%` wall, 4/4 `[IDENT]`) |
| 70 | One-slab plans (small jobs, c135 to c183): the sieve stream waits on trial division, and trial division waits behind ahead fills that hold every SM | local GPU (`nsys` critical path, lab, port) | **DONE, PORTED, GATED & INSTALLED 2026-12-27 (universal output-identical; fat `bench/bench` `a1b64677` (archived `work/port-r70/bench.r70.a1b64677`) vs `4164dfc` `3819ba2e`, 6-arch SASS 100% byte-identical across `664,751,888` B, zero extra VRAM; lab in `work/row70-sched/`, port & gates in `work/port-r70/`).** Fresh `nsys` critical-path mapping on `4164dfc` (`c135`, `c147`, `AS1560`, `c183`) first **falsified all three original Dec 8 scheduling leads** on post-Row-68/76 `sm_120`: **(1) `d_two` double-buffering is moot (0 ms ceiling):** Row 68's early `etd` already finishes `0.77–4.35 ms` ahead of `k_intersect_bitmap` across all four jobs; **(2) confining `k_fill_merged` loses on `sm_120`:** static grid-stride, dynamic atomic counter-fed (`R70_DYN`), and 32-thread (`614×32`) confinement all suffer identical occupancy/MLP latency slowdowns solo (`c183` fill `6.15→7.06→7.75→9.28→10.53 ms` at `8/6/4/3 blk/SM`; unlike I16 where stretched `fill_s1` still fits inside 13.5 ms `k_apply`, 1-slab `fill_s1` ~3.3 ms already exceeds `k_apply` 3.03 ms and overflows into `fill_s0`); **(3) high-priority `st_td` is mixed/harmful at `2^27..2^28`:** eliminates the `sp_end -> isect` gap (`3917→151 µs`, GPU busy `98.9%`), helps tiny `<= 2^26` jobs (`c135` −2.6% to −5.5%, `c147` −2.7% 4/4), but **regresses** `AS1560` (+1.85% to +2.46%) and `c183_8k` (+2.18% to +2.25%) because pulling TD onto `k_apply` forces side-0 and side-1 `k_fill_merged` to collide in L2 — left unported (separately worth checking for Ampere/Ada slabbed `589824` TD starvation). **Two clean host-only wins surfaced directly from the traces and landed in `bench/pipeline.cuh` (~15 lines):** **(a) Lower `PIPE_RS_COARSE_MIN` `2^29 -> 2^28` (plus exact `coarse_smem` occupancy query — `16 KB` at `2^28` vs hardcoded `32 KB`, a launch-agreement faithfulness fix that changes block count on no supported `sm_75..120` arch; all measured speedups come from the `2^28` cutoff and the sync skip):** the Oct 16 `2^29` cutoff predated Rows 63, 68, and 73, leaving every `2^28` slab (`c183 I15 J8192`, 2-slab `c183 --slab-j 8192`, 8-slab `nfs --slab-j 4096` — the exact slab sizes 2 MB cards run) on the old static uncapped `k_resieve_scatter` instead of Row 63/68's dynamic 2-blk/SM `k_resieve_scatter_coarse` (which solves Row 70's item-3 resieve lock-out of `k_apply_sparse`); crossover sweep (`2^25..2^28`) proves `2^28` wins both pipelined and single-queued (`c183_28` single-queued −3.63% wall, resieve −15.1%) while `2^25..2^27` still lose single-queued (+1.8% to +8.0%); **(b) Skip redundant `cudaStreamSynchronize(0)` in `pipe_td_perq` when `preranked && !verify && !want_host` (draining only if `n > C->smcap \|\| n > C->scap` before `pipe_td_grow`):** eliminates the 2.5–3.0 ms host freeze on 1-slab `--fill-ahead` waiting for a starved prior `k_cof_enqueue` (`h_rb->{base,cnt}` already arrived on `st_rs`/`eisect`, phase 2 queues in stream order behind `k_cof_enqueue`), adding an extra −1.9% on top of `2^28` coarse resieve on `c183_28` (`13.15→12.90 ms/q`, 4/4). **Gates (all PASS):** `make check` (`tunedtest`, `tunecheck`, `fillrulecheck`, `cofcheck`, `fbtest`, `slabtest`, `xftest`, `multest`, `ckpttest`, `stoptest`, `jobcheck`), `tunedgate.sh` 48/48, `fillcheck.sh` all arms byte-identical across all 6 jobs (incl. new `c183-i15-28` `2^28` job), `abcheck.sh` 40/40 identical (36 baseline + new `c183.j8192` `cand`+`cof` and `c183.slab28` `cand`+`cof`), explicit `2^28` differential identity (`c183_28` 925 rels, `c183_2s28` 874 rels, `nfs_4k28` 591 rels — all byte-identical), `compute-sanitizer memcheck` 0 errors (`c183_28`, `nfs_4k28`, `c135`), `racecheck` 0 hazards (`c183_28`). **4-round interleaved A/B (`4164dfc` fat vs Row 70 fat, `--no-tuned --no-slab-calib`, 100% `[IDENT]`):** `c183` `I15 J8192` (`1×2^28`) **−8.97%** (`14.325→13.040`, 4/4; lab quiet −7.16% 4/4), `c183 --slab-j 8192` (`2×2^28`) **−9.12%** (`29.660→26.955`, 3/4; lab −3.68% 4/4), `nfs --slab-j 4096` (`8×2^28`) **−11.13%** (`94.745→84.200`, 3/4; lab −8.84% 4/4), `c135` (`1×2^25`) −0.46% (3/4), `nfs` default (`4×2^29` control) +0.53% (2/4, no-op) |
| 71 | `U2` records for `k_fill_atomic`: on small-L2 cards side 0 keeps the card's big fill grid and still makes one 8-byte store per hit | local GPU (port, identity gates), Ampere rental (pricing) | **DONE (committed ce0be68); 3060 −3.4 to −8.2% over two runs; sm_86 default at logI 16 committed 88467db, GATED and confirmed on a real 3060 2026-12-09 (finding 186).** `fill_walk_thread`/`k_fill_atomic` gained a `U2` form, writing `{rec, ibase + k}` as one `uint2` as `k_fill_s0_dyn<true, true>` does. `U2` is granted on any slabbed side-0 fill with an unbounded index and no row tier. Port gates on the 5070: 51/51. RTX 3060 pricing (`ab_r64.sh -u`, 4 rounds, relations identical): ATOMU2 (`--no-fill-s0-dyn`, 589824 + `U2`) beat NEW (`k_fill_s0_dyn` + `U2`) 4 of 4 on every job: `de222b73` −8.13%, c194 −4.16%, AS276 −3.86%. Side-0 fill −25.6/−15.8/−14.1% (`--verbose-q` column; `nsys` blocked on the rental). That is 68-76% of §8's upper bound. Rerun at 88467db, same container (§6): −8.20/−4.19/−3.44%, 4 of 4, each arm within 0.5% of the first run. Default (88467db): `tuned_card_defaults.fill_s0_atomic` on sm_86 at logI 16 → `--no-fill-s0-dyn` when `k_fill_atomic` runs the timed 589824 × 32 grid, so a saved or explicit other `--fill-blocks` keeps side 0 on `k_fill_s0_dyn` as under ce0be68 (review finding); a flag still wins; banner `off (this card's default)`. `TUNED_POLICY` stays 2 (Kyle's call; see §5). tune.sh cannot time this choice. Ada and Blackwell keep `k_fill_s0_dyn` (5070: `k_fill_atomic` + `U2` 2.1% slower). `ab_r64.sh` forces `--fill-s0-dyn` in NEW/NOU2/G3 so it still compares on sm_86, and prints ATOMU2 vs OLD. `tunedtest` 105/105, 5 mutants fail. Gates (`work/s0default/`): 40/40 identity + banner (incl. a test build that takes sm_86's defaults on the 5070: all byte-identical to ce0be68, other grids keep `k_fill_s0_dyn`), `make check` passed, `abcheck.sh` 36/36 for NEW and for the sm_86 test build, fat build OK. Real-sm_86 banner check passed on the 3060 (plain run: `off (this card's default)`, `k_fill_atomic` 589824 × 32 + uint2; `--fill-blocks 294912`: `k_fill_s0_dyn` 224 × 128). Untimed: other sm_86 cards (3070/3080/3090) and Ada with ATOMU2; `bash bench/ab_r64.sh -u` measures both. |
| 72 | Hopper (sm_90): `--sparse-apply` and `--norm interp` by default, and tune.sh on shared multi-GPU hosts | Greg's H200 (NFS@Home, Slurm), port + card-free gates here | **DONE, uncommitted, gated 2026-12-11 (finding 187); second job open.** On an H200 (132 SMs, 60 MB L2, full clocks), c194 gave `--sparse-apply` −10.04%, `--norm interp` −5.12% and both −15.34%. Every arm won 6 of 6 rounds, the default's spread was 0.64%, and relations were identical. `tuned_card_defaults` now turns both on for sm_90, and the help, banner and comments list sm_90 too. `TUNED_POLICY` stays at 2. tunedtest passes 108/108, and a mutant without the sm_90 block fails all 4 Hopper rows. The build is clean but was not run on sm_90 here. tune.sh's busy() now counts only the cards `CUDA_VISIBLE_DEVICES` names, resolved to PCI bus ids through nvidia-smi, and only bench's own card after its first run. An index on a host of mixed cards counts every card until that run. A mapping that proves wrong switches to bench's card, says so and checks it at once. While some cards don't count, the host-wide client pattern does not apply. Unresolvable names, or an nvidia-smi without `gpu_bus_id`, leave every card counting. Kyle's /code-review xhigh found 2 problems: the first version stopped on a mismatch and kept the client pattern host-wide. Both are fixed. tunecheck section 58 adds 20 checks, and tunecheck passes 167/167 under dash, bash 5.2, mawk and the bash < 5.1 emulation; all 5 tune.sh mutants fail. **Open:** de222b73 on the H200 after commit, as a grid tune plus `-n -a "NOSA=--no-sparse-apply NONI=--norm,horner"` as the second job; an H100. |
| 73 | Compact 8-byte lattice walks (`plat_c_t`) and 4-byte continuation cursors for `I * J <= 2^31` | local GPU (port, gates, A/B); Ada/Ampere cross-card confirmation open | **DONE, PORTED, GATED & INSTALLED 2026-12-15 (finding 188; committed `3dde6f1`; universal output-identical; `/code-review xhigh` clean — 0 important findings; fat `bench/bench` `3bf44b88` installed, archived `work/port-r73/bench.r73.fat` vs `HEAD` `bf35c54` fat baseline `50585eb0`).** Proposed by GPT (`work/sieve-review-20261215/`). Full-width `pl_make` stays exact; for whole rectangles `I * J <= 2^31` (every job up through `I16 J=32768`), `plat_c_t` (`__align__(8) { uint32_t w, s; }`, `plattice.cuh`) compresses `plat_t` from 24 B to 8 B and slabbed `walk_*` cursors from 8 B to 4 B by storing increments `< 2^31` verbatim and tagging `>= 2^31` with `0x80000000 \| (inc & (I - 1))` (sentinels `w == 0` for `PL_INVALID`, `s == UINT32_MAX` for `PL_VERTICAL`), clipping `w`, `s`, and `w + s` to `2^31` once on unpack so every step is branch-free `uint32_t` with no wrap and stays `>= xmax` through the last slab. Larger rectangles (`I * J > 2^31`, e.g. `I17` or `I16 J=65536`) and standalone harness paths dispatch cleanly to wide `plat_t` / `uint64_t` via `pl_traits<COMPACT>` (testable via `PIPE_TEST_WIDE_WALK=1`); `rs_walk_one` also checks `walk_cur[k] >= xmax` before loading `plat[k]`. **Multi-arch fat SASS (`sm_75..sm_120`, 38 MB vs 37 MB, 0 warnings):** 0 B stack / 0 spills on all walk kernels across all 6 archs (`k_resieve_scatter_coarse` 32–40r, `k_fill_s0_dyn` 31–40r, `k_fill_atomic` 24–40r, `k_fill_merged` 31–40r, `k_transform` 24–34r); `CF_LMAX=3` (`sm_80`) clean with 0 warnings. **All gates passed:** `make check` (`slabtest` compact mono+slab+sentinel+`I*J=2^31` wide-inc, `xftest` 0/20,480 device-vs-`pl_next64` diffs incl. 988 `>32b`/vertical cases, `fbtest`, `cofcheck`, `tunecheck` 167/167), `abcheck.sh` vs `50585eb0` 36/36 identical, `fillcheck.sh` all byte-identical, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16, `gate_r73.sh` (`c194 J=36864` auto-wide identical to `50585eb0`, `PIPE_TEST_WIDE_WALK=1` parity across `k_rows_walk_next`/`k_fill_s0_dyn`/`k_fill_atomic+U2`, 4-mode `compute-sanitizer memcheck` 0 errors). **Quiet 4-round fat A/B on RTX 5070 (`50585eb0` → `3bf44b88`, `--no-tuned`, 26/28 rounds won, 100% `[IDENT]`):** `AS1560-2050` **−3.77%** (4/4, `4.32→3.10 GB`, **−1.22 GB**), `snfs301` **−2.42%** (4/4, `7.07→6.00 GB`, **−1.07 GB**), `nfs` **−1.93%** (4/4, `7.36→6.18 GB`, **−1.18 GB**), `c135` **−1.67%** (3/4, `1.65→1.59 GB`), `c194` **−1.64%** (4/4, `6.90→5.95 GB`, **−0.95 GB**), `c183` **−1.55%** (4/4, `3.75→3.23 GB`, **−0.52 GB**), `c147` **−0.36%** (3/4, `2.33→2.19 GB`); fill `−2.9%` to `−7.4%`, resieve `−7.7%` to `−13.6%` |
| 74 | Q32 fixed-point small-prime offset arithmetic on dense side-1 thread tier (`logI <= 16`, `J <= 32768`) | local GPU (lab, port, gates, A/B); Ada/Ampere cross-card confirmation open | **DONE, PORTED, GATED & INSTALLED 2026-12-15 (finding 189; universal output-identical; `/code-review xhigh` clean — 0 important findings; fat `bench/bench` `678af502` installed, archived `work/port-r74/bench.r74.fat` vs Row 73 `3bf44b88`, 0 extra VRAM).** Proposed by GPT (`work/sieve-review-20261215/phase.h`). For `2 <= m <= 65536`, `0 <= j < 32768`, `-32768 <= ilo <= 32768`, replaces `ss_first`'s 1- and 2-step magic-multiply reduction and 5-array loads (18 B/entry) on side 1's dense thread tier (`k_apply<..., PHASE=true>`, both `NORM_INTERP` and `NORM_HORNER`) with 3 coalesced loads (12 B/entry: `sp[e]` packs `(m-1) \| ((g-1)<<16) \| (lp<<24)`, `srt[e] = round(2^32 * rt / m)`, `smag[e] = round(2^32 / m)` via band-invariant `pre_phase_u`) and `u = root*j + unit*(-ilo) + 32768`, `c0 = __umulhi(u, m)`. Per-q range check falls back cleanly to magic-multiply if any thread-tier entry has `m > 65536` or `g > 256` (or `logI > 16`, `J > 32768`, `PIPE_TEST_NO_PHASE=1`); `cudaFuncSetAttribute` and occupancy checks cover all `PHASE=true` instances. **Multi-arch fat SASS (`sm_75..sm_120`, 39 MB vs 38 MB, 0 warnings):** identical register & stack budgets to `PHASE=false` on all 6 archs (`40r / 0 B` stack `sm_80/86/89`, `40r / 8 B` `sm_120`), fewer static instructions, fewer `YIELD`s (`3→2` `sm_120`), fewer `BSSY`s (`106→101` `sm_120`, `94→91` `sm_86/89`); 167/167 device functions identical between A/B-timed lab (`a733f0cf`) and production (`678af502`); `CF_LMAX=3` (`sm_80`) 0 warnings. **All gates passed:** `make check` (`slabtest` Q32 boundaries, `xftest` 8/8 incl. `0/1,004,104` GPU Q32 diffs, `fbtest`, `cofcheck`, `tunecheck` 167/167), `abcheck.sh` vs `3bf44b88` 36/36 identical, `fillcheck.sh` all identical, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16, `gate_r74.sh` (`NORM_INTERP`/`NORM_HORNER` vs `PIPE_TEST_NO_PHASE=1`, `J=36864`, `bkthresh=131072` `m>65536` fallback, `--region 15` 64 KB opt-in SMEM, `--no-smallsieve`, 3-mode `compute-sanitizer memcheck` 0 errors). **Quiet 4-round fat A/B stacked on Row 73 (`3bf44b88` → `a733f0cf`/`678af502`, `--no-tuned`, 33/36 rounds won, 28/28 I15/I16, 100% `[IDENT]`):** `c194` **−2.93%** (4/4, apply −4.71%), `nfs` **−2.81%** (4/4, apply −4.49%), `nfs --norm horner` **−2.58%** (4/4, apply −4.23%), `AS276` **−2.35%** (4/4, apply −5.13%), `de222b73` **−1.72%** (4/4, apply −4.60%), `snfs301` **−1.09%** (4/4, apply −3.97%), `c183` **−0.90%** (4/4), `AS1560` **−0.42%** (3/4), `c135` **−0.49%** (2/4, 1 tie); `host per-q` neutral |
| 75 | Per-slab adaptive overflow selector for `--sparse-apply` auto mode (replacing blunt `4200` `s1_mean` cutoff) | local GPU (profile, port, gates, A/B) | **DONE, PORTED, GATED & INSTALLED 2026-12-16 (finding 190; committed `693fcfc`; universal output-identical; CR finding resolved — `OVF` raised `0.90 → 0.99`; fat `bench/bench` `571cdf17` installed, archived `work/port-r75/bench.r75_v3.fat` vs Row 74 `678af502`, 0 extra VRAM, 100% identical `sm_120` SASS).** Post-Row-74 profiling (`work/profile-20261215/`, `work/post74-review/`, `work/row75-sparse/`) showed `SPARSE_APPLY_AUTO_1ROW = 4200` forced dense side-0 `k_apply` on all 40/40 slabs of `snfs301` (`s1_mean = 7,500..17,800`), even though `not_both_even` leaves even rows below `MAX_NS = 9728` and 1-row sparse + `k_apply_ovf_dense` beats dense in full-pipeline wall up to near-saturation (`~98–99%` overflow). Replaced `SPARSE_APPLY_AUTO_1ROW` in `bench.h`/`pipeline.cuh` with `sp_auto_hist_t` (64 slabs): keeps `s1_mean <= 750` (`SPARSE_APPLY_AUTO_2ROW`) for 2-row, runs 1-row otherwise, and switches an individual slab to dense only when its observed 1-row overflow fraction `sp_ovf / rows > SPARSE_APPLY_AUTO_OVF` (`0.99`), re-probing every `SPARSE_APPLY_AUTO_REPROBE` (`32`) dense runs or on a `>= 20%` (`SPARSE_APPLY_AUTO_DROP = 0.80`) side-1 density drop (never poisoning later slabs on q=0). **All gates passed (`CF_LMAX=3` `sm_80` 0 warnings; `sm_120` SASS 100% byte-identical to `678af502`):** `make check` (`slabtest` incl. `check_sparse_auto_hist()`, `tunedtest` 108/108, `tunecheck`, `fbtest`), `cofcheck.sh` (incl. new `sparse-apply adaptive overflow` test), `abcheck.sh` vs `678af502` 36/36 identical, `fillcheck.sh` all identical, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16, `compute-sanitizer memcheck` 0 errors (`snfs301` adaptive + `c183` hi-ovf). **Quiet 4-round fat A/B (`678af502` → `571cdf17`, `--no-tuned`, 100% `[IDENT]`):** `snfs301 60M` **−6.77%** (4/4, apply −10.98%, 96/96 1-row), `snfs301 20M` **−5.62%** (4/4, apply −9.10%, 96/96 1-row), `snfs301 10M` **−2.89%** (4/4, apply −5.32%, 128/128 1-row), `snfs301 4M` **−1.52%** (4/4, apply −4.58%, 61 1-row / 19 dense), `snfs301 --lambda1 3.8` (100% ovf stress) **−0.44%** (3/4) vs dense / **−2.95%** (4/4) vs forced 1-row (6 1-row / 42 dense); extended 2-round high-q sweep `snfs301 120M/200M/300M/400M/600M` **−6.96% / −9.30% / −8.67% / −7.77% / −9.38%** (apply −10.9% to −16.9%, 64/64 1-row vs 80–95% dense); controls neutral with identical slab counts (`de222` −0.22%, `nfs` −0.05%, `c194` +0.05%, `AS1560` +0.32%) |
| 76 | 1-slab `--fill-ahead` early rank scan on high-priority `st_rs` + Q32 `ss_phase_first` helper sharing & summary reporting | local GPU (port, gates, A/B) | **DONE, PORTED, GATED & INSTALLED 2026-12-16/17 (finding 191; universal output-identical; `/code-review xhigh` code clean, doc archive citation fixed; fat `bench/bench` `32e380c7` installed, archived `work/port-r76/bench.r76.fat` vs Row 75 `571cdf17`, 0 extra VRAM, 100% identical 6-arch SASS).** From Row 70 traces (`work/profile-20261215/`, `work/post74-review/`): on 1-slab `--fill-ahead` (`early1`), TD's 10–15 µs rank scan (`k_scan_pass1..3_v4`) on the legacy stream sat starved for `0.4–4.5 ms` behind `st_sv`'s side-1 `k_apply`. When `early1 && fuse_prep && !SLABBED && !C.e14_pending` (with `rk_ng > 0`, `nbitword % TD_GROUP_W == 0`, `rk_nb <= 1024`, `d_gbase && d_bsum` guards -- **the `rk_nb <= 1024` bound was wrong and silently switched this row off for every 1-slab plan at `xmax >= 2^29`; corrected to `d_bsum`'s real capacity in Row 85, finding 194**), launches `k_scan_pass1..3_v4`, `C.ev[0..1]`, and the `base`/`cnt` readbacks on high-priority `st_rs` right behind `eb` (ahead of `k_record_scan`), skipping phase 1 in `pipe_td_perq` while preserving `two_free` and `cudaStreamSynchronize(0)` (so prior q's `k_cof_enqueue` still drains). Also shares `ss_phase_first` (`td.cuh`) between `bench_kernels.cu` and `xftest.cu` and reports `rank scan ahead (--fill-ahead)` and `Q32 thread tier used`. **All gates passed (`CF_LMAX=3` `sm_80` 0 warnings; `sm_75..sm_120` SASS 100% byte-identical to `571cdf17`):** `slabtest`, `tunedtest` 108/108, `ckpttest`, `stoptest`, `cofcheck.sh` (incl. new `fill-ahead early rank` test), `abcheck.sh` vs `571cdf17` 36/36 identical, `fillcheck.sh` all identical, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16, `compute-sanitizer memcheck` 0 errors (`c135` 8 q, `c183` 4 q). **Quiet 4-round fat A/B (`571cdf17` → `32e380c7`, `--no-tuned`, 100% `[IDENT]`, 13/16 1-slab rounds won, `work/port-r76/ab_r76_quiet.txt`):** `c135` (`nq=1200`) **−2.97%** (`2.050→1.970`, 4/4, TD −8.06%, rank −87.9%), `AS1560-2050` (`nq=510`) **−1.37%** (`9.495→9.375`, 4/4, TD −1.95%, rank −96.2%), `c147` (`nq=800`) **−1.24%** (`3.230→3.190`, 3/4, TD −3.44%, rank −91.6%), `c183` (`nq=200`) **−0.66%** (`13.605→13.410`, 2/4, TD −3.45%, rank −96.5%); I16 `nfs` control (`prerank=0`) within noise (`+0.99%` quiet vs `−0.93%` earlier, `rank +0.1%`). Matches GPT's quiet prototype (`c135 −1.90%`, `AS1560 −1.35%`, `c183 −0.63%`) |
| 77 | Warp meeting points (`__syncwarp`), converged `pl_reduce`, and warp-ballot `k_build_summary_g` (from PR #13 `d94c70fa`, `861d21f6`) | **MEASURED on the 5070: no wall-clock win; `pl_reduce` alone is worth keeping. Needs a small-L2 card (3070/Turing) to confirm PR #13's numbers** | **GATED CLEAN & MEASURED 2026-12-22, THEN REVERTED OUT OF THE TREE (2026-12-22, so row 80 could be reviewed and committed on its own). The code is preserved as `work/port-r77/row77.patch` (`git apply` restores it; verified to apply cleanly after the revert) and as the gated binary `work/port-r77/bench.r77.fat`; the A/B harness is `work/port-r77/ab_r77.py` and the per-arch reconvergence report `work/port-r77/sassconv.py`. NOT INSTALLED, because it does not pay on this card.** All GPU gates passed on `bench.r77.fat` vs committed HEAD `7fc9359`: `make check`, **`abcheck.sh` 36/36 identical**, `fillcheck.sh` all byte-identical, `tunedgate.sh` 48/48, `qhcheck.sh` 16/16, `cofcheck.sh`, `compute-sanitizer` memcheck 0 errors x2 and **racecheck 0 hazards** -- so the change is confirmed output-identical. **Quiet 4-round interleaved fat A/B (`work/port-r77/ab_r77.txt`, Firefox closed first per finding 137, `--no-tuned` + `XDG_CONFIG_HOME=/nonexistent`, 100% `[IDENT]`): WALL IS NOISE** -- `c135` -1.87% (2/4, range -6.48..+2.38), `AS1560` -1.94% (4/4), `snfs301` -0.97% (4/4), `AS276` -0.50% (3/4), `nfs` -0.32% (3/4), `c147` -0.30% (2/4), `AS276 I17` -0.17% (2/4), `c183` **+1.24%** (1/4). Against PR #13's -7% to -30% on an RTX 3070, **largest at AS276 I17 (-29.8%), where we measure -0.17%**. **The one real and repeatable effect is `pl_reduce`:** `transform + plattice` -7.05% (`AS276`), -7.27% (`nfs`), -7.97% (`AS276 I17`), -9.69% (`snfs301`) -- consistent in sign and size across every large job, and proved equivalent over **2,162,235,895 cases, 0 differ** (`work/port-r77/`; exhaustive over every root of every prime `p < 2^16` at `logI 10..17`, every prime power `p^k < 2^20`, 400k random primes to 2^31 per `logI` with boundary roots; 3,242,180 vertical-line exits -- 20x PR #13's own 106M check). Transform is too small a share of wall for that to surface on its own. **Read:** PR #13's win was L2 traffic on a 4 MB-L2 Ampere card; this 5070's L2 already absorbs the uncoalesced loads, so the meeting points buy nothing here and the register cost (below) roughly cancels them. **`pl_reduce` MEASURED ALONE 2026-12-22 and it cannot pay on this card, by arithmetic.** HEAD + only the `plattice.cuh` hunk (`work/port-r77/ab_plreduce.py`, 6 rounds, quiet, `abcheck` **36/36 identical**; **SASS isolation exact: 978 of 1002 bodies byte-identical to HEAD, the only changes the 24 `k_transform` bodies**, 4 instances x 6 archs). `transform` reproduces: `AS276` **-7.62%**, `nfs` **-6.93%**, `snfs301` **-6.92%**, `AS276 I17` **-4.88%**. Wall is flat: `AS276` -1.45% (5/6) but range `[-27.94..+0.41%]`, `nfs` -0.04% (4/6) range `[-23.11..+0.78%]`, `snfs301` +0.15%, `AS276 I17` -0.15%, `c183` +0.60%, `AS1560` -1.09%. **The arithmetic says it never could:** the win lands exactly where it is diluted. Where `transform` is a large share of device time (`AS1560` 53%, `c183` 35% -- small `logI`, small bases) `pl_reduce` moves it only **-1.2%**; where it moves it **-7%** (big bases, many primes per warp, so more divergence for the converged tail to recover) `transform` is only **1.3-4.8%** of wall (`AS276 I17` 1.34%, `snfs301` 2.91%, `AS276` 3.73%, `nfs` 4.83%). Best possible wall gain anywhere is **under 0.5%**, and 0.09-0.34% on the big jobs -- below this rig's resolution, which is exactly what was measured. **So: keep `pl_reduce` as hygiene if at all** (zero risk, output-identical, fewer static instructions, equivalence proved over 2.16e9 cases) **but do not carry it as a speedup.** **A CAUTION FOR BOTH A/Bs: the `apply`/`fill`/`resieve` phase deltas are ACCOUNTING ARTIFACTS, not signal** -- this binary provably changes only `k_transform`, yet `AS1560` reported `apply +13.12%`, `resieve +6.94%`, `fill -4.19%`, with single runs swinging `apply` 3.1 -> 4.4 ms inside one arm as work shifts between buckets across concurrent streams. Only **wall** and **`transform`** are trustworthy here; row 77's earlier `apply +25.43%` on `AS1560` and its `resieve` figures were never real. **DECIDED 2026-12-22 (Kyle): `pl_reduce` is PARKED, to be folded into a future maintainability/quality pass rather than carried as a performance change, because it is not faster.** The patch and its equivalence proof keep their value (`work/port-r77/row77.patch`, hunk at lines 232-348 is the `plattice.cuh` part alone); do not re-measure it for speed -- that question is closed by the arithmetic above, not by noise. **A SECOND, INDEPENDENT REASON THE WIN IS DEAD HERE, verified in `work/port-r77/sassconv.txt` 2026-12-22 (raised by a Gemini review, checked against our own dump): on `sm_120` the apply kernels carry NO `YIELD` AT ALL -- 0 of 18 bodies mention one, in either arm -- so ptxas was never losing warp convergence in the thread tier on Blackwell and `__syncwarp()` could only add barrier cost. Every other arch does lose it and the change recovers some: `sm_75` `YIELD 12->10` and `21->19`, `sm_80`/`sm_86`/`sm_89` `10->9` and `5->4` (6 of 18 bodies each), `sm_90` `3->2` and `7->6` (4 of 21). So the reconvergence argument is STRUCTURALLY ALIVE on `sm_86` and structurally absent on `sm_120`, independent of the 48 MB vs 4 MB L2 story -- two reasons pointing the same way, and together they PREDICT the change helps a 3070. **Still open:** take the `__syncwarp` tiers to a 3070/Turing or a rental, where both arguments apply. Detail of how it was built and gated follows, for whoever picks it up on a small-L2 card. Card-agnostic, intended byte-identical, zero new CLI flags; built clean on all 6 archs (`sm_75..sm_120`, 48 `ptxas` warnings, the same 48 as the base -- all pre-existing `.minnctapersm` notices). (1) **`pl_reduce` converged** (`plattice.cuh`): CADO's four in-loop exits made nvcc run the final half-step once per group of lanes leaving together (PR #13's ncu: 4.3x per warp at 3 active lanes, 246 of `k_transform`'s 1035 instructions per entry); the loop now records which test stopped it (`top`) and the tail runs once. **Equivalence proved on CPU: 2,162,235,895 cases, 0 differ** (`work/port-r77/`, old vs new basis AND the derived `plat_t` -- exhaustive over every root of every prime `p < 2^16` at `logI 10..17`, every prime power `p^k < 2^20`, 400k random primes to 2^31 per `logI` with roots `0, 1, p-1, I-1, I, I+1`; 3,242,180 hit the vertical-line path). That is 20x PR #13's own 106M check. (2) **Warp meeting points** in `sieve_small`'s thread tier (BOTH `PHASE=true` row 74 and `PHASE=false`), `k_apply_sparse`, `k_fill_s0_dyn` (`COMPACT`) and `k_resieve_scatter`/`_coarse`: warp-uniform trip count plus `__syncwarp()` per entry, every `continue` restructured. (3) **`k_build_summary_g`** 1 warp per output word with `__ballot_sync`. **Finding 111 caught in the act:** the first build guarded `k_resieve_scatter` with a `!(blockDim.x & 31u)` fallback, and ptxas inlined `rs_walk_one` twice -- 584 -> 912 instructions and a **YIELD it did not have** (2->3, 4->6 on `sm_75`), exactly the no-reconvergence shape finding 111 priced at apply +24%. The fallback was dead code (`bench_main` already refuses `--threads` not a multiple of 32, two checks) and was removed. `work/port-r77/sassconv.py` is the per-arch reconvergence report (registers, stack, YIELD/BSSY/WARPSYNC/VOTE/BRA, fails on a YIELD or stack rise). **Final build's report: 1002 arch x function bodies, 243 changed, 0 FLAGGED** -- no YIELD rise and no stack frame anywhere, and the 48 `ptxas` warnings are the SAME SET as the base's 48, byte for byte. **Open risk the A/B must price:** registers rose on `k_resieve_scatter` (production `<4, ..>` instances `40->46/48` `sm_75`, `42->51` `sm_80`, `40->46` `sm_120`) and on `k_build_summary_g` (`28->33`), enough to cost one resident block per SM on some arch/instance pairs -- set against the coalescing it buys in a memory-bound kernel. **Owed before install:** `work/port-r77/gate_r77.sh` (`make check`, `abcheck.sh`, `fillcheck.sh`, `tunedgate.sh`, `qhcheck.sh`, `cofcheck.sh`, `compute-sanitizer` memcheck x2 + racecheck; refuses to start with anything on the card, restores the base binary on exit, proved to exit nonzero against failing stubs), then a 4-round interleaved A/B with `XDG_CONFIG_HOME=/nonexistent` (PR #13 reported -7% to -30% on a 3070, largest at `I17`/AS276). Binaries: `work/port-r77/bench.r77.fat` (the change) vs `work/port-r77/bench.head7fc9359.fat` (committed HEAD, same toolkit); **`bench/bench` holds the HEAD build, not the change**, so a client cannot pick up an unmeasured siever **SECOND DATA POINT 2026-12-25 (rented RTX 4070, 150 W power limit, sm_89, nvcc 13.0): -5.5%, FASTER IN 4 OF 4 ROUNDS, relations identical.** Measured NOT as a port but in its own tree: row 77 is PR #13's `d94c70f`, and that PR branches from `8bba396`, an ancestor of our main, so each commit builds and measures where it was written (`work/port-pr13/pr13sweep.sh`, identity gate 7/7, `XDG_CONFIG_HOME=/nonexistent`, 4 interleaved rounds, c183 J 16384 24 q; logI 16 skipped, that box lacked `work/applyprof/nfs.job`). 39.21 -> 37.05 ms/q, and **it was the one clear winner of the seven bench-code commits** (next best `861d21f` -1.3%; the whole chain `df8f8d0` -> `ccc9078` is -6.5%, against -7.2% from compounding the arms, the gap being the expected overlap since `d94c70f` and `861d21f` both add warp meeting points). -5.5% at c183/I15 is consistent with the LOW end of PR #13's reported -7% to -30% on a 3070 (largest at I17/AS276), on a different card and geometry. **CORRECTION 2026-12-25 (caught by a Gemini review): an earlier version of this sentence called -29.8% 'our own' measurement. It is PR #13's RTX 3070 figure. OUR measurement at AS276 I17 is -0.17%, as this row says correctly above -- the two numbers are the disagreement this row exists to explain, and mistaking one for the other turned a contradiction into fake corroboration.** **So 'one measurement isn't a result' no longer applies to this row** -- two cards, two geometries, relations identical in both. Full triage table and caveats: `work/port-pr13/NOTES.md`. **THIRD DATA POINT 2026-12-25 (rented RTX 3060, sm_86, 2 MB L2, same harness): -0.2% at logI 15 AND -0.2% at logI 16, 4 of 4 rounds both, relations identical -- i.e. NOTHING, on the small-L2 card this row has been waiting for since 2026-12-22.** So the three points are NOT monotonic in L2 (5070/sm_120/48 MB noise, 4070/sm_89/36 MB **-5.5%**, 3060/sm_86/2 MB -0.2%) and **'it needs a small-L2 card' is wrong as this row stated it.** The SASS evidence already in this row explains the shape: `sm_120` carries NO `YIELD` in the apply kernels so there is no lost convergence to recover, while `sm_86`/`sm_89` both lose it -- so the change needs TWO conditions, an arch that loses convergence AND enough memory headroom for a compute saving to surface. The 5070 fails the first; the 3060 meets the first and fails the second (2 MB L2, ~109 ms/q, three times slower than the 4070 on identical work -- memory-bound, so an instruction-count saving vanishes into stalls); the 4070 is the only card meeting both and the only one that pays. **TENSION LEFT UNRESOLVED: PR #13's -7% to -30% is on a 3070, `sm_86` with 4 MB of L2 -- architecturally the CLOSEST of our three cards to the 3060 where we measure -0.2%.** The likely difference is geometry (the PR's headline is I17/AS276; our 3060 run topped out at I16), which makes **I17/AS276 on a 3060 the deciding run** -- the PR's own strongest case on the nearest card we can rent, and until it runs the mechanism above is a hypothesis that fits three points, not a law. Kyle's 2026-12-22 decision to PARK `pl_reduce` stands; the 4070 result reopens the `__syncwarp` tiers, the 3060 result does not settle them **A SURGICAL ROUTE TO THE ADA WIN, proposed by a Gemini review 2026-12-25 and checked against `work/port-r77/sassconv.txt`: gate `__syncwarp()` on `#if __CUDA_ARCH__ < 1200` in `sieve_small` + `k_apply_sparse` and leave the register-raising kernels out, which takes the 4070's -5.5% for `sm_89` (a large slice of volunteer GPUs) at byte-identical SASS on `sm_120` and ZERO register cost on every arch.** The premise holds where it matters: **0 of 36 `k_apply*` bodies on `sm_86`/`sm_89` show any register rise** (`k_apply_sparse` 40->40, `k_apply` 32/34/40 unchanged), so the apply tier is free on the target archs. **But the review named only `k_resieve_scatter` as the register riser, and that is wrong -- `k_build_summary_g` rises too** (`sm_80` 28->33, `sm_86` 28->31, `sm_89` 29->32, `sm_90` 29->32), exactly as this row already recorded. **So the idea works only if BOTH `k_resieve_scatter` AND `k_build_summary_g` are excluded**, not just the former. With that correction it is the most attractive route left on this row: it needs no new measurement to justify (the 4070 already paid), it cannot touch Blackwell by construction, and it sidesteps the register pressure that was this row's stated open risk. Still wanted first: I17/AS276 on a 3060, the deciding run above |
| 78 | `--fill-rows 4` at `logI 16` on wide GPUs (`>= 64` SMs) (from `greg/main` `a781231`) | local gate 2026-12-22; a `>= 64`-SM card still owed for the win itself | **PORTED + GATED 2026-12-22, COMMITTED as `1d9fa30`.** Byte-identical on this card: `abcheck` 36/36 vs `d280c9f`, `fillcheck` all arms, `make check` 0. `work/port-r78/gate_r78.sh`: **13 checks, 0 failures.** **THIS CARD CANNOT REACH THE WIN** -- 48 SMs vs the 64-SM threshold, so the default build only ever runs the OFF arm. The gate therefore carries a second binary built `-DFILL_ROWS_I16_MIN_SMS=32`, which puts the 5070 on-side and runs the same branches a 132-SM H200 would; the identity arm uses the PRODUCTION binary with an explicit `--fill-rows 4`, because a `DEFS=` build is a PRICING BUILD and refuses `--relations` (`12c3b2d`). **One hunk is NOT in `a781231`:** our `auto_probe_candidate` (from `607cedb`, which Greg's branch lacks) carries its own copy of the `logI <= 15 ? 4 : 0` rule; left alone, `--auto` would calibrate `logI 16` candidates against a tier the real run switches ON. It holds `prop`, so it resolves on the spot and no `FILL_ROWS_CARD` sentinel exists in `pcfg`. Mutants: reverting that probe rule is caught; removing the `!= FILL_ROWS_CARD` guard is caught. **The guard's blast radius is bigger than `a781231` says** -- its message names `--logI 16 --fill-concurrent`, but what actually breaks is EVERY default `logI 16` pipeline run below the threshold (`--fill-merge` defaults on under the truthy `-2`, then the device query refuses it), so a gate testing only the documented command line passes on a broken build. **THRESHOLD RAISED 64 -> 100, 2026-12-22, Kyle's call.** `a781231` drew 64 partly from [finding 107](RESULTS.md#finding-107--fill-was-set-by-its-smallest-primes-single-threads-a-row-banded-tier-plus-cados-side-0-fill-gate-cut-c143-fill-51-and-first-band-wall-26-i13--11-i14-relations-byte-identical-both-are-now-defaults-cado-ablations-its-23-yield-deficit-is-entirely-its-p--96-skip-8-q-in-flight-is-worth-177x-to-it-and-its-eight-cpus-are-sync-spinning)'s 48-SM anchor, "neutral to +1-3% fill" at c194 I16. **That anchor no longer reproduces.** Replayed on the 5070 against current HEAD, same job, bench's own geometry, 3 interleaved rounds: c194 **logI 15 wall -5.24% / fill -19.20%** (finding 107 said -5.5%, so the replay is sound) but c194 **logI 16 wall +17.30% / fill +165.77%** (finding 107 said +1-3%). The I15 arm reproducing and the I16 arm not is what rules out a bad harness: it is that datapoint specifically that moved, two months of fill work (findings 129, 131, 145, 171) having made the walk the tier replaces much cheaper. nfs +19.5%, snfs301 +23.2%, AS276 +18.3% wall agree, and `--fill-merge` is not the cause (tier alone +19.37% vs +19.23%). So the interval is [+17%, -9%] across 48..128 SMs, not [-1%, -9%], and its linear zero crossing is near 100. **100 is no better measured than 64 was**; what changed is the direction of the error -- too low now costs ~a fifth of throughput (64 would have switched on a 76-SM 4080 or an 84-SM 5080), too high only forfeits a gain. **The wide-card anchors (4090, H200, 2026-12-01) have NOT been replayed against current HEAD and may have moved too.** Next datapoint: a 5080 (84 SMs) on Vast; `tune.sh`'s header carries the `-a "R0/R4/R8"` recipe (deliberately NOT in the default grid: three arms lengthen every tune, and `tunecheck`'s `-t` budgets are calibrated to the grid's size). |
| 79 | Packed `uint4` small-sieve table (`spk`) (from PR #13 `861d21f6`, adapted for `PHASE`) | local GPU A/B, 6 rounds, 2026-12-22 | **DONE, measured 2026-12-22, COMMITTED as `d280c9f`.** Byte-identical: **72 of 72 runs** across 6 jobs produced relations identical to `6fa56f8`, and `abcheck` is 36/36. Wall: **AS276-I17 −5.90%** (6/6, [−6.19..−5.70%]), AS276 −2.15%, nfs −2.13%, snfs301 −0.98%, c183 −0.68%, AS1560 −0.48% (4/6). The gain tracks `apply`'s share of wall and the phase overlap: AS276-I17 is `apply` 74.9% of wall at overlap 1.00 (fully serial) and gains most; AS1560 is 34.3% at overlap 1.95 and gains least. **Four** read sites were converted, not PR #13's one: `ss_setup` (4 loads + a separate `slp` -> 1), row 74's `PHASE=true` thread tier (3 -> 1, which is why nfs / AS276 I16 / snfs301 move at all), `k_apply_sparse`'s hand-written two-row tier (5 -> 1), and the tiny-table membership test (now free, off a word already loaded). SASS: `LDG.E.128` 54 -> 234, total load instructions 6829 -> 6246 (-583), one body 36 -> 38 registers (under the 40 cliff), 0 stack, 0 spills, `k_apply_sparse` steady at 40. AS1560's reported `apply` +11.19% against -0.48% wall is the phase-accounting artifact already established in row 77's notes, not a regression. |
| 80 | Upstream correctness, safety & Windows MSVC fixes (`greg/main` + PR #13) | **DONE: items 1-3 and 6 committed 607cedb, item 4 (ECM low-B1 fold) gated and committed 6fa56f8.** Nothing owed | **DONE 2026-12-22 (`607cedb` + `6fa56f8`).** **REVIEWED 2026-12-22 (`/code-review xhigh`): 10 findings, ALL FIXED in the tree.** Two were real bugs in this row's own new code, both reproduced and both now covered by MUTATION-PROVEN tests (the fix was verified to be the only thing standing between the test and a failure): **(a) a leading `+` was negated into `-+10`** -- `parse_exact_integer` accepts `+` and copies the token verbatim into `cs[]`, so `c0: +10` with a negative leading coefficient wrote an `A0 -+10` msieve cannot read, and the writer still returned 0, so the broken `.fb` went out silently. Present in BOTH writers (`neg_dec` in `autoparam.c` and `negate_decimal` in `job_to_msieve.sh`); both strip the sign and re-apply it, and zero now negates to zero in every spelling. **(b) `job_to_msieve.sh` keyed negation off the highest coefficient index PRESENT, not the highest NONZERO one** -- a job padded with `c6: 0` above a negative `c5` was written unnegated, which is exactly the production failure the row exists to prevent, and it disagreed with `autoparam.c`, where `P->deg` is already the highest nonzero. Also fixed, pre-existing and in the same function: **`cN:18` with no space silently became `0`** (the awk compared `$1` to `"cN:"`, so the unspaced form never matched and the caller substituted 0 -- a DIFFERENT POLYNOMIAL in `msieve.fb`, undetectable until the linear algebra yields only trivial dependencies), and **CRLF job files failed outright** (`error: 'rlim:' must be a non-negative integer` on `oracle/AS276.job`, a real file in this tree; `poly.c` handles CRLF, so `--auto` worked where the script did not). `read_key` now parses both spellings, strips `\r`, and distinguishes "key absent" (fine for a sparse coefficient) from "line present but unreadable" (fatal). **Cross-writer check: the two writers now agree byte-for-byte on the `N`/`A`/`R` lines of all 26 complete jobs in the tree, 0 disagreements** (the 27th, `work/sfagrid-20261124/de222b73.job`, has no `n:`/`Y0`/`Y1` and is refused by both, as at HEAD). One judgment call was REVERSED by the review: **an `n:` the check cannot be run against is no longer fatal.** `poly_check_n` returned -2 for any `n <= 10`, which made a hand-written `n: 7` smoke-test poly exit 1 where it used to load. "Cannot check" must never be reported as "wrong", so -2 (`n <= 10`) and the new -4 (wider than the build carries) are now treated exactly like a malformed `n:` -- warn, clear `n:`, skip `msieve.fb` output, LOAD THE FILE -- and only a well-formed `n:` that contradicts the polynomials is fatal. Return codes are now distinct (-1 wrong, -2 too small, -3 unparsable, -4 too wide, -5 bad degree) instead of overloading -3, and `RUNBOOK.md` says so. Both directions are mutation-proven: forcing "cannot check" back to fatal, and dropping the refusal of a contradicting `n:`, each fail `fbtest`. The remaining six were comment and test-hygiene fixes, all of which had WRONG NUMBERS in them: the chain-break comment claimed "141 option names; five arms accept two spellings" (actually **143 names**, verified two ways) and now carries a recount recipe instead of a figure that rots, `sizeof(bigint_t)` is **88 bytes not 80**, `BIG_LIMBS` lives in **`fbgen.c` not `fbgen_lib.c`**, the 640-bit `MAXLIMB` cap is **unreachable** (poly_t's `y0s`/`y1s` are `BN_DEC_MAX` = 122 bytes, so the parser refuses over 121 digits, about 401 bits) so it is headroom rather than a limit, the new `fbtest` consistency case named the wrong root (`m = -Y0/Y1 = 4`, not 9), and `autoparamtest` read back a file without asserting the `fopen` succeeded, so one check could pass vacuously on an empty buffer. Regression sweep after all fixes: **all 32 `.job`/`.poly` files in the tree still load, 0 refused.** **COMMITTED by Kyle as `607cedb` 2026-12-22.** **ITEM 4, THE ECM LOW-B1 FOLD (Greg `170303e`), IS APPLIED TO THE TREE AND PROVED ON THE HOST; the GPU gate is owed.** Greg's commit applies cleanly to `7fc9359` and our tree has exactly the single caller each that his diff assumes. **The arithmetic, checked independently before applying:** D = 60 and stage 2 writes every prime `q = vD +/- u` with `0 < u < D/2` and `v >= 1`, so its smallest reachable prime is `60 - 29 = 31` -- `(B1, 30]` really was covered by NEITHER stage, and the build refused B1 below 30 outright. `cf_ecm_s2_lo(b1) = max(b1, 30)` is where stage 2 actually starts; stage 1 carries everything below it. The `if (!e) e = 1u` fold is safe because `e == 0` can only happen for `p > B1` (for `p <= B1` the loop runs at least once), and `u` is guaranteed to be one of the 8 mask residues because `q` prime `> 30` forces `gcd(q, 60) = 1`. **PROOF, host-side and exhaustive: `work/port-ecm/ecmproof.cpp`, 92,439 cases, 0 bad.** It asserts the property that actually matters -- that stage 1 and stage 2 **PARTITION** the primes `<= B2`, each contributed exactly once -- over every `B1` in 2..200 against a dense `B2` sweep (including the whole former-refusal band `B1 < 30`), the `29` vs `30` boundary where `lcm(1..29) == lcm(1..30)`, and `B1` to 2000 above the fold. Every stage-2 mask bit is decoded back to a prime with an INDEPENDENT residue table (cross-checked against `cf_ecm_baby`, since decoding with the shipped table would hide a change to it) and the recovered set compared against the primes in `(lo, B2]` -- which is what makes that bound load-bearing rather than decorative. It also compares the opcode stream against the unfolded one, because **the count is not the work**: `npp` stays correct if a folded prime is counted and then emits no opcodes, which is exactly what dropping `if (!e) e = 1u` does. The harness is generated VERBATIM from `cofac.cuh` by `work/port-ecm/mkharness.sh`, which refuses to run if the expected lines moved (it caught an off-by-one in its own anchors during setup) so the proof cannot silently drift into testing nothing. **Mutation-proven, all four caught:** dropping the `e = 1` fold 13,085 bad; starting stage 2 at `b1` instead of `lo` 49,455; `s2_lo` clamping to `D` instead of `D/2` 27,233; the fold bound using `D` instead of `D/2` 14,509. **THE GATE IS BUILT AROUND GREG'S OWN TRAP, and this is the thing to not get wrong:** the port is UNREACHABLE without the two `bench_main.cu` guards (the `--ecm-b2` refusal at `B1 < 30` and the `B2 = 0` derivation), both one layer above `cf_ecm_dev_init`. His first gate had **both arms exit 1 on the control and the fix alike**, which as he puts it "is what a refusal that never reaches the code under test looks like" -- and a relation-hash comparison cannot catch it, because the default path never goes near the new code. So `work/port-ecm/gate_ecm.sh` is a **differential on REACHABILITY**: it asserts the OLD binary FAILS the low-B1 cases and the NEW one does not, and **fails if the two arms agree**, however green either looks alone. Eight stages: the reachability differential at `--ecm-b1 20 --ecm-b2 2000` (expect OLD exit 1, NEW exit 0 with `pi(30) = 10` prime powers where `pi(20) = 8`), the derived-B2 differential at `--ecm-b1 20` (OLD `B2 = 0` silently, NEW `B2 = 600`), the fully-folded `--ecm-b2 25` case (`B2 <= D/2`, 0 giant steps: stage-1-only ECM by arithmetic rather than by a flag), the `29`/`30` boundary pinned on identical PRAC ops, identical giant steps AND byte-identical relations, the default path byte-identical to OLD, **`compute-sanitizer` memcheck on the `s2nv == 0` path where `d_s2mask` stays NULL and `k_cofac<L,1,0>` is dispatched** (a null mask reaching a kernel that reads it is the one new way this can crash), `cofcheck.sh`, and `make check`. It refuses to start with anything on the card and puts the pre-gate `bench/bench` back unless it passes, so an ungated siever is never left where a client can exec it. **GATED CLEAN ON THE GPU 2026-12-22 (`work/port-ecm/gate_ecm.out`, GATE EXIT 0, 0 failures), and Greg's own numbers reproduce exactly on the 5070.** The reachability differential resolves the right way: `--ecm-b1 20 --ecm-b2 2000` is **OLD exit 1 (refused by the validator) vs NEW exit 0 with 10 prime powers and 33 giant steps**, and `--ecm-b1 20` is **OLD `B2 = 0` silently with 8 prime powers vs NEW `B2 = 600` with 10** -- so the arms genuinely differ and the new code is provably reached rather than refused above it. The fold is visible in the plan line exactly as the arithmetic predicts: **8 = pi(20) before, 10 = pi(30) after.** Fully folded (`--ecm-b2 25`, `B2 <= D/2`): 0 giant steps, exit 0. Boundary: `B1 29` and `B1 30` give **58 PRAC ops, 33 giant steps and byte-identical relations**. Default path byte-identical to OLD at 37 relations. **`compute-sanitizer` memcheck 0 errors on the `s2nv == 0` NULL-mask path.** `cofcheck.sh` **120 PASS / 0 FAIL** (Greg reported 117; ours has 3 cases since added), `make check` exit 0. **Device SASS is 1002/1002 IDENTICAL to HEAD on all six archs** -- the fold is entirely host-side, which is what bounds the risk to the plan the host proof covers. **The gate is proved able to fail:** re-run with OLD = the NEW binary it reports 3 failures and exit 1, naming the real one -- "the two arms must DIFFER here: both B2=600 -- the new code is not being reached". **Two bugs in the gate itself were found and fixed before trusting it:** `run()` was called inside a command substitution, so the exit status it recorded died with the subshell (`set -u` aborted the gate rather than passing it -- the right failure, but it gated nothing); and the binary-restore trap keyed on the failure count, which is 0 during an abort, so it now keys on an explicit `passed` flag. `bench/bench` holds the gated ECM build. (1) **MSVC `C1061` option chains, DONE** -- and our longest chain was **81 links**, past the 89-link chain `cl` refused at about link 80, so the Windows build was very likely already broken. Split at the same `--slab-fill-blocks` / `--td-ahead` boundary Greg used, giving 37 / 44 / 49 / 6 links (the `--auto` work had already added a 4th chain). **Differential gate: all 143 option names x 3 argument forms, plus an unknown option, give byte-identical stdout/stderr and exit status before and after** (single-arch builds of both trees), and the accepted-option set is unchanged. (2) **Negative leading algebraic coefficient, DONE** (PR #13 `caeb63ba`) -- `msieve -nc3` refuses `A_d < 0` and **exits 0**, so a job sieves, filters, solves the matrix and then reports no factor for a reason more relations cannot fix. `autoparam.c`'s `neg_dec()` and `job_to_msieve.sh`'s `negate_decimal()` write `-F` (every `A0..Ad` flipped, `R0`/`R1` untouched) as decimal STRINGS, so coefficients past 64 bits survive; both print why. New `autoparamtest` case checks every A line, the absent-coefficient `0`, and `R0`/`R1`; **proved to fail against a mutant** `neg_dec` (2 checks fire). (3) **Common-root validation, DONE** (`greg` `fe69c2e`) -- `poly_check_n()` in `poly.c` tests `F(-Y0, Y1) == 0 (mod n)` with a schoolbook `PB_LIMBS=140` bignum, refusing a file that pairs polynomials from different jobs or carries the wrong `n` (it happened in production on NFS@Home). Reconciled with our existing non-fatal `n:` parse: an absent or malformed `n:` still loads, a well-formed one that disagrees is fatal. **Gated: all 39 `n`+`Y0`+`Y1` files in `oracle/` and `work/` satisfy the identity under an independent Python oracle, all 9 `oracle/` polys still load, a file with no `n:` still loads, and both a `c0` off by one and another job's `n:` are refused with exit 1.** (6) **`rfb.c` `MAXLIMB` 8 -> 20, DONE** -- 640 bits, matching `fbgen_lib.c`'s `BIG_LIMBS`, since both parse the same `Y0`/`Y1`; free, as `big_mod` iterates the actual limb count. (5) **already in or not applicable**: `tunecheck.sh`'s `fake_clear` is present and ahead of Greg's (it also clears `CUDA_VISIBLE_DEVICES`/`CUDA_DEVICE_ORDER`); the duplicate mixed-width banner (`5fe6e52`) **cannot occur here** -- it needs `--cof-async`'s second `cofq_t`, and we have one `cofq_init` call site, so it becomes a **prerequisite of row 82** rather than a fix now. **All six items are now done:** (4) `greg` `170303e`, folding `(B1, D/2]` into ECM stage 1 for `B1 < 30`, is gated and committed as `6fa56f8` **POST-REVIEW FIXES, 2026-12-22, COMMITTED as `1d9fa30`, from `/code-review max` over `f6e2f2b..HEAD`.** (a) **`job_to_msieve.sh` wrote a silently wrong polynomial.** A coefficient key PRESENT but with no value became `A<i> 0`, exit 0, no message -- the `.fb` then describes a different polynomial than the job, every relation still verifies against the siever's own polynomial, and nothing notices until the linear algebra yields only trivial dependencies. Two defects compounded: awk runs its END block on the way out of `exit 2`, where `if (!found) exit 1` overwrote the status, so `read_key_strict`'s rc==2 arm was dead; and that function's `exit 1` runs in the command substitution's SUBSHELL, so `\|\| coeff[i]=0` swallowed it. **`607cedb` is what made this silent** -- the previous version wrote a malformed `A<i> ` that msieve would have rejected. Fixed: `found` is set before the empty-value exit, and the status is read in the parent (1 = absent, a legitimate zero; 2 = present but empty, fatal). (b) **The two `.fb` writers disagreed on line count** (pre-existing): the shell looped to the highest index PRESENT, `autoparam.c` to `P->deg` = highest NONZERO, so `c6: 0` above a nonzero c5 got a trailing `A6 0` from one writer only. Shell now stops at `lead_idx`. (c) **`tune.sh`'s new arm filter was dead code** -- it sits inside `if [ -z "$ARMS_GIVEN" ]`, which runs only when no `-a` was given, and `--fill-rows,0` can only arrive via `-a`. Moved to the validation loop, where user arms pass, matching that loop's existing `--fill-blocks 0` refusal. (d) **`cofac.cuh` stage-2 watchdog** warned on B2 alone, so a high-B1 pair was warned about work it does not do. NOT reverted to the old giant-step test: Greg moved off that deliberately (the count moves with D, and upstream D 30 -> 210 made it fire 7x late). Now tests the span stage 2 walks, `b2 - cf_ecm_s2_lo(b1)`, guarded against unsigned underflow -- D-independent as before, and identical to within 30 for every derived configuration. Proof `work/port-ecm/watchdogcheck.c`: **4,004,290 cases, 0 bad**, asserting the new test never warns where the old did not; `wdextract.sh` refuses to run if the warning site stops matching the model, and catches all 3 mutants. (e) **`run_bench` leaked `hpk`** when the packed-table memcpy failed, since `CK` returns past the `free`. Now frees first and reports after. **One review finding was REFUTED:** `cofcheck.sh`'s three `--ecm-b1 2` cases were called stale after `6fa56f8`; the reviewer could not run them, and they pass with their exact pinned counts (7, 10, 17), `cofcheck` EXIT 0. **Still owed (needs the card):** `cofcheck` + `make check` on the rebuilt binary. |
| 81 | `--sym`: algebraic orbit reuse for symmetric SNFS polynomials (from `greg/main` `42d7a52`) | local GPU (`symcheck`, A/B on symmetric SNFS) | **DONE 2026-12-31 ([finding 198](RESULTS.md)) -- ported, gated, DEFAULT ON (Kyle's call, matching Greg).** Greg measured ~−25% wall at orbit size 2 and ~−37% at size 4 (T4/A100, verified byte-identical on H200). Detects exact even (`rho -> -rho`) and reciprocal (`rho -> rho^-1`, skew 1) symmetries in `sym.c`, groups roots at the source (resume-safe), and reuses the leader's side-1 prep + fill + apply for followers on `--sq-side 1`. Untouched on GNFS (~2,000 lines incl. `symcheck` and MSVC fixes `3dba293`/`d51f7a6`). **TEST CASE NOW IN-TREE (2026-12-31): `oracle/2_2742L.job` satisfies all three preconditions** -- SNFS (Cunningham 2,2742L, 275 octic), EXACT-EVEN `rho -> -rho` (every non-zero coefficient sits on an even power: `4x^8 - 4x^6 + 2x^4 - 2x^2 + 1`), orbit size 2 (Greg's ~-25% case), and `--sq-side 1` by its own header (`lss: 0 -> algebraic special-q`). It is the ONLY job in `oracle/` with either symmetry -- all eight others test as none, and it is NOT reciprocal (coefficients are not palindromic, skew 0.9226 not 1), so orbit size 4 still has no local case. It is also I17/J15, so [finding 196](RESULTS.md#finding-196----sparse-apply-reaches-logi-17-by-splitting-each-row-into-chunks-not-by-widening-anything-206-on-an-octic-174-on-as276-and-the-two-bugs-both-came-off-the-row-count)'s gain and this row's stack on the same job. **Priority raised on user-base grounds, not Kyle's queue (his call 2026-12-31):** this siever is faster than Greg's and more widely used by independent people on their own numbers, so "Kyle does not sieve symmetric SNFS" does not imply nobody does. **MEASURED on the installed `0b3af03a92cd4694`: wall 159.82 -> 132.83 ms/q (+16.88%, range +16.45..+17.39, 5/5), rel/s +20.32%, 4 of 4 q shared** (re-measured after the code review; the pre-review binary gave +16.69%/+20.03%, so the VRAM-margin fix did not cost the gain) -- and it STACKS with finding 196: 257.56 -> 160.09 -> 133.38, a 48% total reduction on the one job class that is ~20% of the cuda queue's relations. Greg's ~-37% at orbit 4 stays HIS number: `sym4er` does not sieve at any q range (45-digit n, a host-side symcheck case), so orbit 4 is unpriced here. Small symmetric jobs are too small to RESOLVE: `sym6e` at ~3.5 ms/q gave -0.98% then +2.32% on two runs of the same experiment (sign flipped, 3/5 wins both times), so neither figure is a result. Relation SET unchanged where measured (939 both sides, 0 unique to either; the ORDER moves) though the documented contract still permits set differences. **REVIEWED 2026-12-31 (`/code-review xhigh`): 13 findings, all legitimate, all fixed**, including TWO live crashes the suite could not reach (a wrong-width walk-cursor copy under COMPACT, and `tuned_step` resurrecting the `--slab-fill-ahead` that `--sym` suppressed -- the latter a FIELD failure, since `tuned.txt` ships with the clients) and a checkpoint fingerprint that did not cover `--sym`, fixed legacy-safely so existing checkpoints still resume. Two new `cofcheck` arms cover the two crashes, both proven against the pre-fix binary. Gates: `symcheck` 5/5 with both controls live (and now failing at 1 PASS/4 FAIL when pointed at an empty oracle dir, where it used to pass), `abcheck` 43/43 vs the pre-sym `ba7d9b8a`, `cofcheck` exit 0 with both new arms, `schedcheck` 28/28, `fillcheck` exit 0, and `--sym` == `--sym-no-reuse` byte-identical on four shapes including COMPACT+slabbed. Deferred with row 84: `pipe_inst_reserve()` must be restored in the `--sym` VRAM check when `--instances` lands Re-profiled 2026-12-31 ([finding 199](RESULTS.md#finding-199--the-2026-12-31-re-profile-the-critical-streams-occupancy-is-the-lever-overlap-was-never-free-and---sym-turns-a-75-overlapped-pipeline-into-a-64-serial-one)): the gain converts only **22.3%** of the 130.27 ms/q of side-1 GPU work it removes, because most of it was hidden; ~95.0 ms/q of that is the orbit halving and ~35.3 ms/q is de-contention of the calls that remain. It also leaves the symmetric job **39.8% exposed** on side 1's fill+apply, which is row 88. |
| 82 | `--cof-async`: off-loop cofactor flush & checkpoint (from `greg/main` `e8480db`, `c053175`, `cdaac97`, `d292da4`, `ac176c7`, `5fe6e52`, plus `thread_local g_cof_peak` from `f2e9618`) | local GPU (crash/SIGINT, permanent gates, 4-round A/B) | **DONE, PORTED, GATED & INSTALLED 2026-12-30 (DEFAULT ON under `--pipeline --cofactor`, universal output-identical; fat `bench/bench` `9abc8f59` installed, archived `work/port-r82/build/bench_r82_fat`, vs Row 70 `a1b64677`; `work/port-r82/`).** Double-buffers only the 26 per-batch device arrays (`cofq_spare_bytes(Q)` = **~88 MB VRAM, 0 MB pinned host RAM** vs Greg's ~181–194 MB + 86.5 MB host) on a single persistent worker thread (`mutex` + `condvar`, spawned once inside `try`/`catch` with guaranteed `pthread_sigmask` restore and synchronous `cudaSetDevice` handshake) and a low-priority `cudaStreamNonBlocking` stream (`thread_local g_cof_stream` / `g_cof_peak`, relocating all flush launches/events/memsets/D2H copies incl. `cf_run_rounds_mixed` and `cofq_test_hash`). **Hardening beyond upstream (audit + Claude first pass + `/code-review xhigh`, all fixed & verified):** (1) spare admission (`cofq_spare_bytes + PIPE_VRAM_MARGIN <= free`), stream creation, and worker startup placed **last** after every sieve admission check (`--fill-concurrent`, `--q-pipeline`, `--fill-ahead`, `--resieve-scan`, `--slab-fill-ahead`), using raw `cudaError_t` checks (never `CUDA_CHECKED`) so an OOM degrade prints nothing to stderr and never latches `g_last_cuda_err` / `probe_stats->oom`; (2) `cofa_stop(&A)` runs at `done:` **before** `pipe_finalize_outputs` (closing upstream's mid-band error use-after-close); (3) shared `flush_in_loop(fl_slab)` wired into **both** Row 65's `pay_e14` deferred-`E[14]` growth path and the main enqueue site, with lock-free opportunistic join hoisted outside both; (4) `cofa_wait` copies back Row 69's `width_prev_valve` and `mix_seen[2]`; (5) `watchdog.h`/`.c` gained `wd_mute_thread` + `W.aux_phase` so muted worker `wd_phase` calls (`q.checkpoint` / `fsync`) stay visible in stall reports without clobbering `W.phase`, and blocking tail/stop waits set `wd_phase` first; (6) end-of-band `cofa_wait` + `cofq_writer_wait` live inside `cofac_tail` so `wall clock per q, COMPLETE` stays exact; (7) `!qpipe` preserves `cudaDeviceSynchronize()` under `--no-cof-async`; (8) `g_last_cuda_err` and `pipe_checkpoint`'s `warned_no_id` are `std::atomic`, `A.inflight_n` keeps progress `+%u cand` accurate during flushes, `slabcal_probe` clears `ccfg.cof_async = 0`, and CLI refuses `--cof-async`/`--no-cof-async` outside `--pipeline` (`rc=2`), under standalone `--cofac` (`rc=2`), and explicit `--cof-async` without `--cofactor` (`rc=1`). **Device SASS parity (100% host-only):** **153/153 kernels byte-identical across all 6 archs (`sm_75..sm_120`, `600,466,332` B total)** vs `work/port-r70/bench.r70.a1b64677`, and same-TU `sm_80` vs clean `HEAD` (`94,058,958` B) `cmp -s` identical; `CF_LMAX=3`, `-DPIPE_COF_ASYNC_NO_SPARE`, and `-DCOFQ_TEST_HASH=1` build clean. **All gates PASS:** CPU (`chunksimcheck` 50,042+50,035+28, `ckpttest`, `tunedtest` 108/108, `wd_aux_test`, `--verify-only`, CLI refusals); targeted `work/port-r82/gate_r82.sh` (`c135` 4-flush qpipe/noqp/inline/base 4-way `cmp`-identical; `AS276` 4L mixed 2-flush `cmp`-identical + 1 banner; `--target-rels 200000` `1753q` vs `1745q`, `delta=8q`, one-sided exact prefix; 5× repeated `c135` 4-flush 5/5 identical; `SIGINT` + `SIGKILL` at `1.5s`/`3.5s` resume `cmp`-identical; `compute-sanitizer memcheck` ×3 0 errors; `racecheck` 0 hazards; `PIPE_COF_ASYNC_NO_SPARE` silent degrade + explicit refusal + inline quiet); permanent GPU gates (`abcheck.sh` vs `a1b64677` **43/43 identical**, 0 failed, 0 skipped — adds `c143.inline`, `c183.concurrent` `cof`, `c143.target.inline` strict `cmp`, one-sided async `stop` prefix, and positive async/inline engagement witnesses; `cofcheck.sh` PASS; `fillcheck.sh` 6/6 jobs identical; `qhcheck.sh` 16/16 PASS incl. `c194.cc` & `c194.cc.mc` deferred-`E[14]` memcheck 0 errors; `tunedgate.sh` 48/48 PASS). **4-round interleaved A/B on RTX 5070 (`work/port-r82/ab_r82.py`, `work/port-r82/gatelogs/ab_r82.log`, `--no-tuned --no-slab-calib`, `XDG_CONFIG_HOME=/nonexistent`, 48/48 `[IDENT]`):** wins 6/6 jobs with 0 regressions and `0.0 ms` host wait on every flush — `c135` (5f) **−1.00%** (`2.005→1.985`, 2/4+1t, `inloop 0.05→0.00`), `c183` (3f) **−1.02%** (`23.635→23.395`, 3/4, `inloop 1.12→0.00`), `c194` (7f) **−0.89%** (`76.910→76.225`, 3/4, `inloop 3.72→0.01`, `cofdev 4.01→6.39`), `c194 --no-q-pipeline` (6f) **−0.60%** (`98.175→97.585`, 3/4, `inloop 3.63→0.07`), `nfs` (3f) **−0.19%** (`75.695→75.550`, 3/4, `inloop 2.50→0.01`), `AS276` 4L mixed (3f) **−0.64%** (`79.155→78.645`, 4/4, `inloop 3.96→0.01`, `cofdev 4.93→6.63`). Smaller than Greg's H200 (−2.1% to −2.9%) because post-Row-62/69 ECM is already 2–3× faster and post-Row-50p2/68/74/79 the 48-SM 5070 is SM-saturated during sieving (so overlapping `k_cofac_ecm` stretches `cofdev` ~1.4–1.6×, netting ~20–30% of `inloop` plus hiding slow-FS checkpoint `fsync` stalls off the q-loop). Operational note: on tight-VRAM cards where the ~88 MB spare legitimately degrades, `abcheck.sh`'s async witness fails loudly by design (use `NEWARGS=--no-cof-async`) |
| 83 | Small-L2 / cross-card scaling: startup slab calibration (`greg/main` `101cbfc`, `slabcal.cuh`) vs L2-aware fill passes (PR #13 `a63ed082`, `81cc11df`) | small-L2 GPU (Ampere/Turing rental) + local GPU | **PORTED (Greg's `101cbfc` only), HOST-PROVED & CARD-MEASURED 2026-12-23, COMMITTED as `8b06f79`; DEFAULT ON.** `bench/slabcal.cuh` + `--no-slab-calib`, `bench/calibcheck.sh`. Skipped from `101cbfc`: the VRAM chooser (and with it `PIPE_RC_NOVRAM`) and `--instances`. **Deviation from upstream: `SLABCAL_PROBE_Q = 4`, not 1** -- at one q the probe ranks the rungs BACKWARDS on this tree, because cross-q overlap is a far larger share of wall after rows 60/61/62/74 than in the sweep that set upstream's one-q policy. Getting 4 q to a probe needed a PRIVATE `sqgen` built above `qlist[0]`, since upstream passes a NULL generator on purpose so a probe cannot eat the run's special-q. **Host proof `work/port-r83/laddercheck.c`: 4,494 cases, 0 bad, 7/7 mutants caught**, and it found that upstream's stated precondition is INCOMPLETE -- unimodality alone does not justify a greedy walk with a stop threshold; every step to the optimum must also clear the margin. 1,909 of 3,367 unimodal shapes stop early, worst case forfeiting 146%. Safe to ship because all twelve measured cards are in the guaranteed class (narrowest real pre-optimum step 3.0%, the A10's) and the failure mode is a MISSED GAIN, never a regression. Its cost bound also caught the `PROBE_Q = 4` change pushing worst-case startup 5.9 s -> 18.8 s. **ALL TIMINGS WERE RETAKEN**: every measurement first taken on 2026-12-23 was against a card running Kyle's `msieve -nc2` LA benchmark in 60 s bursts with 20 s waits, which a point sample of `nvidia-smi --query-compute-apps` cannot see. `work/port-r83/quietab.py` replaces the point sample with a 30 s continuous-quiet window (longer than the neighbour's off-gap), a during-run watch that discards a contaminated run, and a LIVE Windows counter check -- `ab_r79.py`'s had been dead code behind an unconditional `return []`, and its settle was 9 s; both fixed there too. The live check at once caught **Firefox** cycling 8.6-14.0% on the 3D engine (finding 137's case). **On a provably quiet card: calibration kept the correct default 48/48** across two independent 24-run batches, 0 discarded -- so the earlier 2-in-23 mis-pick rate was CONTENTION, not the cold start it was diagnosed as, and `slabcal.cuh`'s warm-up band is now documented as not evidence-backed and first to delete. 1 slab beats 2 at logI 15 by **+14.9%** (22.38 vs 25.71 ms/q, 6/6 interleaved rounds, relations identical). **The q crossover MOVED on clean data**: the inversion is between 1 q and 2 q, not 2 and 4, so `PROBE_Q = 4`'s stated reason ("the first rung that ranks correctly") was wrong -- TWO is; 4 is kept as one rung of margin on the curve's most fragile point, and at nq=1 the gap is 2.0%, EXACTLY `SLABCAL_MIN_GAIN`, which is why the pre-deviation code picked different plans on consecutive runs. **The built-in slab default is a genuine local optimum in BOTH directions at all three real geometries** (`plansweep.sh` rewritten -- it had swept c183 at logI 16 with J 16384, a geometry no job runs -- plus the new `plansweep_up.sh`, because calibration and the old sweep only ever walk DOWN): c183 I15 auto 16384 (down +14.9%, +25.3%); nfs I16 J32768 auto 8192 (down +13.5%, +25.8%; up +7.3%, +60.3%); snfs301 I16 auto 8192 (down +8.1%, +13.9%; up +49.0%, +77.7%), relations identical throughout. So `SLAB_PERF_REGIONS` has NOT gone stale despite rows 60/61/62/74/78/79. Gates: `abcheck` **36/36 identical** vs pre-row-83; `calibcheck` **17/17** on its first ever run, 3/3 mutants caught; `fillcheck`/`qhcheck`/`cofcheck`/`make check` all EXIT 0; `tunedtest` 108/108. `tunedgate` came back **47/48** -- a SELF-INFLICTED failure: this row's `--no-slab-calib` guard put a flag on argv that `tuned_overrides()` reports as an override. Fixed in `tuned.c` by adding it to `TUNED_BASE_OK`, which is the honest call (it RESTORES the derived plan every saved entry was tuned under; `--slab-j` stays out because it IMPOSES one), the real mismatch being caught by the slab-class note at `pipeline.cuh:7886` which reads the POST-calibration plan. `over[]` feeds only that note's text, never the verdict; `abcheck` 36/36 confirms. **48/48** after. **STILL OWED: the "steps down correctly" path has never executed on any card we own** -- what is gated here is that calibration does not BREAK a card whose default is already right; that it HELPS a small-L2 card rests on Greg's numbers (-32% T4, -15 to -18% 3070), not ours. `calibcheck`'s step-down branches are consequently still ungated. Also owed: whether `SLABCAL_REPEATS = 2` is enough, by measuring run-to-run spread rather than inheriting the constant **CODE REVIEW 2026-12-23 (`xhigh`): six real defects, all found AFTER `calibcheck` passed 17/17, because that gate only inspected stdout.** Four were the same class -- process-wide state leaking from a MUTED PROBE into the real band. (1) **`--auto` paid a whole ladder per probe point**: the guard tested `slab_calib`/`slab_j`/`quantum`/`nq`/`qlist` but not `cfg->probe_stats`, and `pcfg = *base_cfg` carries `slab_calib = 1` into both probe `run_pipeline` calls. Measured **+60%** on the auto calibration phase with the geometry search live (13.8 s vs 8.6 s; +30% pinned), and each probe would have been timed on a plan chosen for that probe, so the search compared shapes under different plans. After: 8.6 vs 8.6, final band still calibrates. (2) **notes escaped `runlog_quiet`** (`runlog_note` bypasses it via `runlog_write_note_flat`): 6 `bucket` and 6 `q-pipeline` notes in the run log against 1 each, describing plans only probes ran. (3) **muted probes spent the real band's warn-once budgets** -- `++g_warned_bucket_ovf == 8` is evaluated as a `runlog_warn` ARGUMENT, so it is charged before the message is dropped; 17 probes exhaust budgets of 8 and 4 and the real band's first genuine overflow then reports nowhere, with stderr the only BOINC channel. (4) **the real band stopped printing its norm setup**: `norm_verbose` is cleared after the first q and never restored, so the first probe spent it into /dev/null -- 2 blocks with calibration vs 4 without, a silent change to default output and the block `oracle/PARITY.md` cross-checks `log2(maxnorm)` against. (5) **the `--no-slab-calib` gate guard aborted the gates**: under `set -e` an assignment whose command substitution fails kills the script, so `cofcheck`/`fillcheck` would exit 1 printing NOTHING against any binary predating the flag -- the opposite of the comment above it, in a file carrying four warnings about that exact hazard. (6) **the probe generator inherited `cfg->qmax`**, so a closed single-q range called `sqgen_create` with qmin > qmax: 7 `q range must lie in` lines and a silent fall back to the one-q probe this file exists to avoid; the same fallback was reachable unannounced via `--nq 1`, `--q/--rho` and a one-entry `--qlist`. All six fixed; also `cudaPeekAtLastError` -> `cudaGetLastError` (a latched probe error would have blamed the real band's kernel), a refused PLAN given its own `SLABCAL_RC_NOPLAN` instead of reporting "it reported no special-q", the resumability-advice chain gated on `!calib_pass`, and `cfg.calib_pass` given the explicit default its own block's comment demands. **`calibcheck` gained 5 checks for these leaks (now 23) and reports 18/23 EXIT 1 against the pre-fix binary, all five failing.** One of those checks was vacuous on first draft -- it used `--qrange 120000000:120000000` and 120000000 is not a special-q for this poly, so the band was empty and calibration declined on the `!nq` guard; caught only by running it against the pre-fix binary and seeing it PASS. **Recorded, NOT fixed:** `--fill-gate-shift`'s card default is still decided from the PRE-calibration plan (`gplan` built from `cfg.slab_j`, always 0 when calibration runs), so on a small-L2 card stepping 1 slab -> 4 the gate-2 bitmap would newly fit a third of L2 but the shift stays at the coarse plan's value -- a missed default on exactly the cards this row targets; it needs the plan final before the default is chosen and cannot be tested here. Also: with `--qlist` the probe sieves synthesised q rather than `qlist[1..]`; the walk-state drift assert runs after the probes it protects; and a multi-slab plan measured with cofactoring OFF may not fit once the real band allocates its cofactor queue **GATES COMPLETED 2026-12-25 (the identity gap from 12-23 is closed).** The suite had been stopped by PID mid-`tunecheck` when the card was handed back for an LA run, leaving `abcheck` un-run against the post-review binary -- so the 36/36 recorded above described `bench.r83.prereview`, not what was installed. Both arms have now run against the INSTALLED binary: **`abcheck` vs `bench.r83.prereview` (the six review fixes alone) 36 cases, 36 identical, 0 failed**, and **`abcheck` vs `bench.r83base` (the whole row) 36 cases, 36 identical, 0 failed**. So the review fixes move no relation -- including the one-q decline, which does change which plan a `--nq 1` run executes without changing what it finds. `make check` **EXIT 0** (tunedtest 108/108, tunecheck 167/167, jobcheck 13/0, multest 0 of 34 failed, xftest 0 of 8 failed, ckpttest passed; the two FAIL lines in its output are its deliberate must-fail control arm at 556dc15). With the post-fix gates from 12-23 (`calibcheck` 23/23, `tunedgate` 48/48, `fillcheck`, `qhcheck` 0 memcheck errors, `cofcheck`, all EXIT 0), **row 83 is fully gated on this card and nothing is outstanding against it here.** What remains needs hardware this project does not have: the step-down path, and the `--fill-gate-shift` ordering noted above **MEASURED ON A SMALL-L2 CARD 2026-12-25 -- A RENTED RTX 3060 (sm_86, 28 SMs, 2 MB L2), via `work/port-r83/card3060.sh`. ROW 83 PAYS, AND A SECOND DEFAULT IS WRONG.** At logI 15/J 16384 the 3060 resolves to the SAME one-slab plan as the 48 MB 5070, because `SLAB_PERF_REGIONS` is one constant (32768) for every GPU and never consults L2. **Calibration stepped it to 4 slabs / 4096 rows: 109.85 -> 90.16 ms/q, -17.9%, faster in 5 of 5 interleaved rounds, relations identical, and 10 of 10 runs picked 4096.** Spreads 0.14% and 0.57% (a dedicated Linux rental, no Windows side). Calibration announced 20.2% against a measured 17.9% -- ~2 points optimistic, right sign and magnitude; on the 5070 a one-q probe INVERTED this ranking, so `SLABCAL_PROBE_Q = 4` is what makes it right. **`calibcheck` returned 24 of 24 against the 5070's 23 of 23, and the extra check IS the result**: the step-down branch asserts two things where the default-kept branch asserts one, so row 83's previously ungated path is now gated. **Plan sweep, both directions, relations identical throughout** -- logI 15 (J 16384): 16384 **109.70** (default), 8192 98.24 (-10.4%), 4096 **90.12** (-17.8%); logI 16 (J 32768): 32768 573.42, 16384 447.75 (-21.9%), 8192 **382.54** (-33.3%, the default), 4096 **365.71** (-36.2%), 2048 395.35 (-31.1%). logI 16 is the first COMPLETE UNIMODAL CURVE WITH AN INTERIOR MINIMUM we have measured, supporting Greg's unimodality premise on our tree; its 8192 -> 4096 step is -4.4%, clearing `SLABCAL_MIN_GAIN` of 2%, which is the extra condition `laddercheck.c` showed unimodality alone does not supply. **So the built-in default is wrong at logI 16 as well, by 4.4% against the 4096 optimum** -- less than logI 15's 17.8%, but logI 16/J 32768 is what the big NFS@Home jobs run. **The optimum is 4096 rows/slab at BOTH geometries** (4 slabs at logI 15, 8 at logI 16), i.e. it tracks the CARD and not a fraction of J -- exactly what one global constant cannot express; wants a third card before being called a rule. **ANSWERED 2026-12-25: calibration finds the optimum at BOTH geometries.** Run at logI 16/J 32768 it walked 8192 -> **4096 rows/slab, 8 slabs** and announced 3.7%, giving **362.96 ms/q** against the sweep's 382.54 default and 365.71 for that same plan (0.75% agreement = noise), so **-5.1% recovered at logI 16** on top of -17.9% at logI 15, with the sweep's optimum chosen at both WITHOUT being told the curve; 7 probes (vs 9 at logI 15) means it tested below 4096 and rejected it, matching the sweep's 2048 at 395.35. **The probe's error is not systematically biased** -- 3.7% claimed vs 5.1% delivered here, 20.2% vs 17.9% at logI 15, i.e. off by a point or two in EITHER direction, which is what a cheap estimator feeding a greedy walk should do (biased low stops the walk early, biased high walks past the minimum). Cost 11.4 s at logI 16 and 4.3 s at logI 15, paying back in ~580 and ~220 special-q. **CAVEAT: the 3060 logI 16 runs carried no `--fb1`** (`nfs.roots1.m16` is 257 MB and was not on the rental, so `card3060.sh`'s conditional `fbarg` dropped it and the calibration run was matched to it) -- internally comparable, NOT comparable to local numbers taken with the real roots file; the logI 15 numbers used `oracle/c183.fb1` and are unaffected. **RECOMMENDATION, now evidence-backed: SHIP IT ON.** It gains 17.9%/5.1% on a 2 MB card and declines to act 48 of 48 on a 48 MB card for 1.4 s of startup -- it helps exactly the cards NFS@Home is mostly made of and gets out of the way on the rest. The earlier 'ship OFF' note in PORT_NOTES is withdrawn on this evidence. `card3060.sh` bug found by its own output and fixed: `idle_now` assigned a variable named `rows` and phase 4's loop variable was also `rows`; `sh` has no function-local scope, so `wait_idle` reset it to 0 between the bounds check and the run and every arm got `--slab-j 0` (= auto) -- one plan five times, printing five plausible times and a trivially-true 'relations identical across plans'. Guard variables now `_g`-prefixed, and each arm must prove it ran the rows/slab it asked for **THE OTHER HALF OF THIS ROW IS NOW MEASURED (2026-12-25, same rented 3060, `work/port-pr13/pr13sweep.sh`): PR #13's `a63ed082` IS WORTH -20.4% AT logI 16 AND -5.5% AT logI 15 ON A 2 MB CARD, 4 of 4 rounds each, relations identical** -- measured not as a port but in its own tree, since PR #13 branches from `8bba396`, an ancestor of our main. On a rented 36 MB-L2 4070 the same commit is -0.4%, so this is row 83's thesis arriving from a second direction: a fill path that never consults L2 leaves ~20% on the floor at logI 16 on a small-L2 card and nothing at all on a large one. **`81cc11df` is SUBSUMED, not independent:** it is the other 'auto by L2' fill commit and on the card where that logic should pay most it delivers +0.1% at logI 16 -- `a63ed082` precedes it in the chain and has already taken the win, so port `a63ed082` and leave `81cc11df`. **The 'vs' in this row's title is still OPEN and triage cannot close it:** both changes attack fill traffic against a small L2, so they may overlap, and every PR #13 number was taken in a tree that predates rows 80 and 83. The cross-tree hint on this one card is a MIRROR IMAGE -- our main with calibration ON is 90.16 ms/q at logI 15 against the PR chain's 106.70, and the PR chain is 309.01 at logI 16 against our 362.96 -- i.e. each tree is ~15% ahead exactly where the other is behind, which is the signature of COMPLEMENTARY changes rather than redundant ones (if one idea simply dominated it would lead at both geometries). That is a hint, not a result: different trees, and the logI 16 numbers on both sides were probably taken without `work/applyprof/nfs.roots1.m16` (257 MB, absent from that container earlier the same day). **DECIDING RUN, cheap and well defined: port `a63ed082` onto current HEAD and A/B it on a 2 MB card at logI 16 with calibration ON.** Full triage: `work/port-pr13/NOTES.md` **RETRACTION ON `81cc11df`, 2026-12-25 (caught by a Gemini review, then verified in the commit): I called it 'SUBSUMED, port `a63ed082` and leave it' on the strength of +0.1% at logI 16. That was the SAME MISREADING this sweep has now produced three times -- an inactive feature printing a tidy ~0%.** `81cc11df` carries its own thin-factor-base guard: `bench_main.cu:4227` computes R = probes per side-0 entry per slab and if `R < cfg.fill_gate_rmin` (default **28.0**) it sets `fill_gate_passes = 1`, i.e. switches the banding OFF and falls back to `a63ed082`'s coarse gate. **The commit's own comment gives `c183 66, c220 12`** -- so at logI 15/c183 R is about 66, comfortably above the floor, and the **-0.7% at 4 of 4 rounds there is a LIVE measurement of a real (small) win**, while `nfs.job` at logI 16 has a large rational FB where R can sit below 28 and the +0.1% is probably a NO-OP. Neither reading is 'subsumed'. **This is settleable with no card time at all:** the run PRINTS which way it went (`# gate banding: %.1f gate probes per side-0 entry per slab (keep above %.1f): banded / not banded`), so `grep 'gate banding' pr13sweep-20261225-1714.log` on the rental answers it. `pr13sweep.sh` now gates on that string the same way it gates the q-shape arms. **TWO PORTING TRAPS that triage in the PR's own tree structurally CANNOT see** (raised by the same review; both verified here). (1) **The fill kernel differs between the trees.** Row 71/`88467db` set `fill_s0_dyn = 0` for `card_def.fill_s0_atomic` on the timed grid -- `bench_main.cu:4576` -- so a 3060 at logI 16 on CURRENT MAIN runs side 0 on **`k_fill_atomic`**, where PR #13's base ran `k_fill_s0_dyn`. `a63ed082` does touch both (its own print is `--fill-passes: k_fill_atomic in N region bands per slab`, so banding `k_fill_atomic` IS the commit's main event, not a gap) -- but main's `k_fill_atomic` has since taken uint2 records and `3dde6f1`'s COMPACT walks, so the hunks will not apply and must be hand-merged into a kernel whose body has moved. **A port that lands the banding only in `k_fill_s0_dyn` would measure ~0% on the very card that showed -20.4%, and would read as 'row 83 already took it'.** (2) **The pre-calibration ordering nit, now tripled.** `a63ed082` derives BOTH `fill_gate_coarse` and `fill_passes` in `bench_main` from `slab_make_plan(cfg.logI, cfg.log_region, cfg.J, 0u, **cfg.slab_j**, ...)` and the L2 size -- the identical pattern to `--fill-gate-shift` at `bench_main.cu:4555`, already on this row's open list. Ported naively, `slabcal` would probe candidate plans WITHOUT the L2 fill rules the chosen band then runs with. Compute all three per candidate plan inside `slabcal` and again from the final calibrated plan. **MECHANISM for why calibration and `a63ed082` are complementary rather than redundant** (same review; region arithmetic verified, gate arithmetic corrected): with the default `log_region = 14`, calibration's chosen 4096 rows/slab and the shift this card actually runs, logI 15 leaves **8192 regions and a 2 MB gate = 1.0x the 3060's L2**, while logI 16 leaves **16384 regions and a 4 MB gate = 2.0x L2**. So slabbing alone can bring logI 15 within reach of a 2 MB L2 and provably cannot do the same for logI 16, where stepping further to 16 slabs loses to per-slab TD/resieve overhead (395.35 ms/q, measured). `a63ed082` splits only FILL into bands and coarsens only the GATE, adding no slabs -- it attacks exactly the residue slabbing leaves. **CORRECTION 2026-12-25: I called the review's gate figures '2x low'; they were RIGHT and mine were 2x high.** `FILL_GATE_SHIFT_DEFAULT` is 3 (`bench.h:1149`) and a 3060 never qualifies for the `>= 48 MB`-L2 card default of 2 (`bench_main.cu:4551` wants the shift-2 gate inside L2/3), so it runs shift 3. My figures came from `g2_bytes = (xmax_b + 31u) >> 5`, which is specifically the SHIFT-2 gate in bytes -- gate bytes at shift s = xmax / (8 * 2^s). The variable is not misnamed and the code is not wrong: the '2' in `g2_bytes` is the shift, and its comment checks out at 16 MiB for I16 auto-slabbed to 8192 rows. The '128 bytes per open append line' is still NOT verified here. **`81cc11df` RESOLVED from the log the same day: `R = 26.4` at logI 16 (NOT banded) and `R = 74.6` at logI 15 (banded)** -- so its +0.1% measured a disabled feature and its **-0.7% at 4/4 rounds at logI 15 is live**. It missed the floor by only 1.6 of 28.0 (6%), and since the guard is a heuristic rather than a law, **whether banding would have paid on `nfs.job` anyway is untested; `--fill-gate-rmin 26` answers it in one flag** and should be run before 28.0 is trusted as the floor for every job **PORTED 2026-12-25 (`a63ed082` only), GATED CLEAN, NOT INSTALLED — the deciding A/B is still owed.** `bench/fillrules.cuh` (new) + `--fill-gate-coarse` / `--fill-passes`; full record in `work/port-a63ed08/PORT_NOTES.md`. **It is a provable NO-OP on this 48 MB-L2 card** -- both rules switch themselves off at >= 16 MB, which is what makes the local gates meaningful (any difference at all would be a bug) and why the gain CANNOT be measured here. **THE MAIN WORK WAS THE ORDERING FIX, and it closes this row's `--fill-gate-shift` nit as well.** Upstream resolves both rules once in `bench_main` from `cfg.slab_j`, which on this tree is the PRE-calibration request: on any card where `slabcal` moves the plan -- every small-L2 card, i.e. exactly the cards these rules exist for -- the band would run fill rules computed for a geometry it is not using, and each probe would run with rules computed for a DIFFERENT rung than its own. Since the rules change which kernel shape the fill takes, a rung can be ranked on a fill it would never run: that is how a calibration picks the wrong plan and then reports a confident percentage for it. `fill_rules_for_plan()` is therefore called three times -- `bench_main` (pre-calibration plan, for `--help`, the banner and every path that never calibrates), `slabcal_probe` (per CANDIDATE rung) and `run_pipeline` (the FINAL calibrated plan) -- and `--fill-gate-shift`'s card default moves with them. That forced the rule to become IDEMPOTENT: as a one-way `if` it was fine once and wrong three times, since a plan whose gate no longer fits would keep a shift granted to the plan before it; it now applies the card default or restores the base default and REPORTS which, because with an idempotent rule 'the value changed' is no longer a safe way to infer provenance. **THREE BUGS FOUND IN THE UPSTREAM COMMIT WHILE PORTING.** (1) **A dropped-records bug:** upstream ends the last band at `(nregion * (p+1) / np) << log_region`, but `xmax` is NOT guaranteed to be a whole number of regions -- `pipeline.cuh` tests that very invariant twice -- so where it is not, the last band stops below `xmax` and every record above it is SILENTLY LOST. Not a crash, just fewer relations; upstream's geometries were region-aligned so it never surfaced, and it would not have surfaced in our 3060 sweep either. The last band now takes `xmax` directly, in both the slabbed and the one-slab merged path. (2) **Undefined behaviour:** `--fill-passes` passes `walk_next` as BOTH input and output for intermediate bands, which under `__restrict` is UB -- `a63ed082` introduces that aliasing with the qualifiers still on and `ccc9078` five commits later had to remove them. Folded in here, with the aliasing that requires it; **the -20.4% was measured on a binary carrying that UB.** Kept on `k_fill_s0_dyn`, which is never handed an aliased pair. (3) The banner covered only the slabbed banding path, so a one-slab `--fill-merge` arm that banded and one that quietly did not were indistinguishable to the gate. **Also wired into the U2 branch of `k_fill_atomic`, which is THE branch an sm_86 card takes at logI 16** (row 71 / `88467db` turns `fill_s0_dyn` off there): banding only the plain branch would have measured ~0% on the one card the rule exists for and read as 'row 83 already took it'. **GATES. `bench/fillrulecheck.c` is NEW and in `make check`: 26 checks, 0 failed, PROVED ABLE TO FAIL BY 7 MUTATIONS, 7 CAUGHT** (pass cap 4->8, coarse trigger L2/2->L2/4, frontier 128->64 B, frontier limit L2/2->L2, gate-size formula off by 2x, the shift rule made one-way again, banding allowed unslabbed). It is a HOST gate on purpose: the auto path cannot be reached on a 48 MB card at all, so the rule is checked against the numbers upstream's own commit message states for its 4 MB-L2 RTX 3070 -- **2 passes at 32,768 regions and an 8 MB gate at 2^29 positions and shift 3, both reproduced from one plan** -- plus the >= 16 MB switch-off, the 2 MB 3060's values at both measured geometries, the cap, the L2/2 trigger (not L2/4: upstream measured +1-2% from coarsening a 2 MB gate), `l2 == 0`, user-named flags surviving, and idempotence. One failure there was MINE, not the code's: the unslabbed case wants D = 4, not 3, because at 2 MB of L2 the quarter-limit is 512 KB and D walks one step further than on the 4 MB card. **`fillcheck.sh` gained 18 forced arms** (coarse at D = 1/2/3/5, with shift 0, with the row tier, with and without `k_fill_s0_dyn`; passes at 2/3/4/7, gated and ungated, with `--fill-merge`, with `--sieve-skip 1`, and both together) -- **215 arms across 5 jobs, ALL BYTE-IDENTICAL**, and on the two slabbed jobs every `--fill-passes` arm ran LIVE rather than exempt. Each arm must now prove it ran the feature: asking for banding on a slabbed plan and not getting it FAILS, while a one-slab non-merge plan cannot band and is exempted LOUDLY, so a run where every arm was exempt cannot be mistaken for a run where every arm passed (8 mutation cases). **`bench/bench` still holds the HEAD build, not the port, so a client cannot pick up an unmeasured siever.** **STILL OWED: the 2 MB card at logI 16 with calibration ON** -- whether `a63ed082` pays ON TOP of this row's calibration is the question triage could not answer and this port does not answer either; plus the GPU gate suite (`abcheck`, `tunedgate`, `qhcheck`, `cofcheck`, memcheck + racecheck), and `calibcheck.sh` coverage of the per-rung derivation, which needs a small-L2 card to observe **CODE REVIEW 2026-12-25 (`xhigh`), ON THE PORT: nine findings, every one verified real, all nine fixed; three of them in the gating layer, where the kernel arithmetic was clean.** (1) **THE WORST WAS A HOLE IN MY OWN GATE.** The `--fill-passes` banner was printed from `cfg->fill_passes` alone, but the launch loops additionally require `nregion >= fill_passes`, and a gated side-0 fill running in `k_fill_s0_dyn` is **not banded at all** -- so the banner could announce '7 region bands' for a run that made one launch, and `fillcheck.sh` was grepping that line as its PROOF. The new arms could therefore pass VACUOUSLY: byte-identical for the trivial reason that they ran the base configuration, which is the exact failure those arms exist to catch. The proof now comes from `pipe_side_sieve_issue`, which prints only when `np > 1` really holds, **once per side**: `--fill-passes: side N fill in P region bands per slab`. The banner was reworded to `--fill-passes requested: ...` so it cannot match the gate's pattern. (2) **A SIDE-COVERAGE FACT THAT ONLY THE NEW LINE MAKES VISIBLE, and it bears on the deciding A/B:** on this 5070 with the default gate, **only side 1 bands** (`--fill-passes: side 1 ...` alone), because side 0 is the gated side -- it receives `cfg->fill_gate ? S1.survbits : NULL` at `pipeline.cuh:4864` -- and takes `k_fill_s0_dyn`. With `--no-fill-s0-dyn` **both sides band**, confirmed in one run. So the 3060's -20.4% is a BOTH-SIDES measurement, since row 71/`88467db` turns `fill_s0_dyn` off for sm_86 at logI 16; a card that keeps `s0_dyn` on gets strictly less of the win. Banding `k_fill_s0_dyn` is NOT done here (upstream does not either) and is now the obvious next lever if the A/B pays. (3) **THE '>= 16 MB L2 SWITCH-OFF' CLAIM WAS FALSE AS I WROTE IT** -- in this row, in `PORT_NOTES.md`, in the `Makefile` and in `fillrulecheck.c`. The trigger is the GATE'S SIZE AGAINST L2, not L2 alone. At logI 16 with jmax 32768 (`--region 16`) the shift-3 gate is **32 MB against an L2/2 of 24 MB, and the rule sets `coarse = 2` ON THE 48 MB DEVELOPMENT CARD** -- verified by a direct probe against `fillrules.cuh`, not by argument. So a local run CAN reach the auto path, and the `Makefile`'s stated reason for keeping the gate on the host rather than behind a card was overstated; what is true is that the DEFAULT REGION TARGET makes a big-L2 card exempt. `fillrulecheck` group 2 now pins **both** halves, and the 'provable no-op on this card' claim above is to be read with that qualifier. (4) **The runlog could name a configuration the band never ran:** `bench_main` emits its `fill` note (with `shift=N`) BEFORE calling `run_pipeline`, i.e. before calibration has chosen the plan those values depend on, and the re-derivation lands in a local `fcfg` the caller never sees -- the mixup finding 78's method note exists to prevent. An authoritative `fill-plan` note (`gate-shift= coarse= passes=`, with `(card)`/`(auto)` provenance) is now emitted from `run_pipeline` where the resolved values are. (5) **`--fill-gate-coarse` was a silent no-op with the gate off** while its sibling `--fill-gate-shift` was refused one line above; now refused too, since timing it that way yields a clean 0% and no diagnostic anywhere. (6) **`fillrulecheck` could not fail by not running:** it counted its checks and never asserted a floor. Fixed, and then the first fix was found INSUFFICIENT by mutation -- an early `return` skips an assertion at the end of the same function, so the checks moved into `run_all()` and the count assertion into `main`. An early return after block 1 is now caught (**29 checks, 8 mutations, 8 caught**). (7) **`walk_pass` was allocated for the gated side**, which the `!gate_bits` guard guarantees never reads it -- a full `fb->n * sizeof(walk_t)` of dead VRAM per side on a tree where the >= 9 GB queue is a hard budget. (8) `--help` printed `--fill-gate-shift`'s default line under `--fill-passes`: my insert had split the flag from its own default. (9) `clean` did not remove `fillruletest` and `.PHONY` did not list `fillrulecheck`, unlike every sibling. Also reconciled: two comments I had added stated OPPOSITE rationales for banding a gated fill -- the one-slab path claimed gated frontiers are too small to matter while the slabbed path deliberately bands the gated side 0 and credits it with the win. The exclusion is INHERITED FROM UPSTREAM AND UNMEASURED, and now says so. **RE-GATED AFTER ALL NINE: `fillcheck.sh` 215 arms, all byte-identical, 0 FAIL, EXIT 0** (27 exempt = 3 one-slab jobs x 9 pass-arms, each named), **`fillrulecheck` 29/29 with 8/8 mutants caught** **THE DECIDING A/B IS IN, 2026-12-25, SAME RENTED 3060 (`work/port-a63ed08/ab_a63ed08.sh`, `-c 4164dfc` vs parent `8b06f79`): THE PORT PAYS ON TOP OF CALIBRATION. logI 16/J 32768: 356.64 -> 326.72 ms/q, -8.4%, faster in 4 of 4 rounds, relations identical (258/run). logI 15: 89.68 -> 88.69, -1.1%, 4 of 4, relations identical (190/run).** Identity gate 2/2, card L2 read as 2 MB from bench's own grid line. **GEMINI'S PREDICTION LANDED, AT BOTH GEOMETRIES: calibration now chooses 8192 rows/slab where HEAD chose 4096**, because each rung is probed WITH its own fill rules, so a rung that was losing to per-slab overhead now wins. **Every engaged value matches the rule applied to the rung calibration actually chose** (checked against `fillrules.cuh` directly, not by argument): logI 16 at 8192 = 32768 regions, 4 MB frontier, 8 MB gate -> **passes 4, coarse 4 = 1 bit per 128 positions**; logI 15 at 8192 = 16384 regions, 2 MB frontier, 4 MB gate -> **passes 2, coarse 3 = 1 bit per 64 positions** -- both exactly as printed. Note logI 15 at HEAD's 4096 rows would give **passes 1**, i.e. no banding at all, so at that geometry THE PLAN CHANGE IS WHAT CREATED THE BANDING; this is the per-rung derivation earning its keep rather than a cosmetic refactor. **SIDE COVERAGE CONFIRMED IN THE FIELD, exactly as the review predicted: at logI 16 BOTH sides band** (row 71 turns `fill_s0_dyn` off for sm_86 there) **and at logI 15 only side 1 does** -- and the gains are -8.4% against -1.1%. Geometry differs too, so that is not a clean attribution, but it is the obvious first explanation and it is **cheap to test: rerun logI 15 with `--no-fill-s0-dyn`**, which should band side 0 as well. **OVERLAP, the question this row's title posed, is now ANSWERABLE and the answer is 'largely the same win by two routes'.** Triage measured `a63ed082` ALONE in the PR tree at 413.00 -> 328.77; our HEAD with calibration is 356.64 and the port takes it to 326.72. **Both routes land within 0.6% of each other** (328.77 vs 326.72), so calibration adds almost nothing on top of `a63ed082` at logI 16, and the port adds 8.4% on top of calibration -- they are not complementary there, they are two ways to reach the same plateau, and applying both is worth only the better of the two plus a fraction. **A SHARP, CHEAP CONSEQUENCE WORTH ONE RUN: under the port, calibration at logI 16 walks to 8192 rows/slab, which IS the built-in default** (row 83's own sweep: 'nfs I16 J32768 auto 8192'), so its 11.4 s of startup now buys NOTHING at that geometry; `--no-slab-calib` should match 326.72 and save it. At logI 15 the default is 16384 and the port picks 8192, so calibration still earns its keep there. **NOT YET MEASURED, and it is the one gap in this result: whether 8192 is actually optimal UNDER THE PORT.** Calibration's probe is approximate by +/-1-2 points (this row, both directions), and the port changes the per-slab fill cost that sets the optimum, so `--slab-j 4096` against `--slab-j 8192` with the port should be pinned directly before 8192 is trusted. **THE REMAINING GAP TO THE FULL PR CHAIN IS ACCOUNTED FOR: 326.72 against the chain's 309.01 is 5.7%, and `861d21f` -- the one unported commit with a real win -- measured -5.9% at logI 16 in triage.** It is 'packed small-sieve table, warp meeting point in `k_fill_s0_dyn`, coalesced summary build', i.e. it improves **the very kernel that does not band**, so it and this port are complementary by construction rather than by hope. That makes `861d21f` the next port and gives it a predicted value before any card time is spent. **RECOMMENDATION: SHIP THE PORT ON.** -8.4% at logI 16/J 32768 -- the geometry the big NFS@Home jobs run -- on the card class NFS@Home is mostly made of, 4/4 rounds, relations identical, and a provable no-op at the default region target on >= 16 MB of L2 **FOLLOW-UPS, 2026-12-25/26, same 3060 (`work/port-a63ed08/followup3.sh`): THE PORT RESHAPES THE PLAN CURVE AND MOVES THE OPTIMUM TWO RUNGS, TO A PLAN THE PLANNER STRUCTURALLY CANNOT CHOOSE.** Plan pinned with `--slab-j`, calibration off, logI 16, relations identical (258) at every rung and every executed plan read back from bench's own `j-slabbing:` line: **16384 316.92 / 8192 328.84 / 4096 365.87 / 2048 394.81**, against row 83's HEAD curve at the same geometry (16384 447.75 / 8192 382.54 / 4096 365.71 / 2048 395.35). So the port is worth **-29.2% at 16384, -14.0% at 8192, +0.04% at 4096 and -0.14% at 2048** -- i.e. **NOTHING at or below 4096 and a great deal above it**, which is exactly the shape the mechanism predicts: the gain scales with regions per slab, i.e. with the append frontier. The arithmetic confirms it rung by rung (checked against `fillrules.cuh`): 2048 gets `passes 1`, i.e. no banding at all, and 4096 gets `passes 2` which brings its band to 1 MB -- the same 1 MB a single pass already gives at 2048 -- so there is nothing for banding to win down there. **16384 WINS DESPITE A WORSE BAND (2 MB, because the pass cap of 4 binds), because fewer slabs means less per-slab TD/resieve overhead: the port removes the fill penalty that made big slabs lose, and the overhead saving then dominates.** **TWO INDEPENDENT REASONS CALIBRATION CANNOT REACH 16384, neither of them a defect in this port.** (1) At 16384 rows a slab holds **65536 regions, over `SLAB_PERF_REGIONS` = 32768**, so `slab_make_plan` will never offer that rung at all. (2) Calibration only ever walks DOWN from the built-in default, which at logI 16 is 8192 (this row's own sweep, and `plansweep_up.sh` exists because of it) -- the optimum is now one rung ABOVE the default, on the side it cannot search. **So 3.6% is being left on the table (328.84 -> 316.92) and `--slab-j 16384` collects it in one flag.** Against HEAD-with-calibration the port at its true optimum is **-11.1%**, not -8.4%. **NEXT PROBE, cheap and with a stated hypothesis: `--fill-passes 8` at 16384**, where the cap of 4 leaves the band at 2 MB against the rule's own 1 MB target -- the only rung in the curve where the rule is cap-saturated. **CALIBRATION AT logI 16 UNDER THE PORT IS NOW MILDLY HARMFUL: same plan both ways (8192), ms/q 0.0% (328.85 vs 328.88), and 7 s of startup per run** -- so it pays 7 s to arrive at the built-in default and 3.6% short of the optimum. At logI 15 it still earns its keep (default 16384, port picks 8192). **`--no-fill-s0-dyn` IS NOT THE ROUTE TO SIDE COVERAGE: +10.7% at logI 15 (88.44 -> 97.94).** Banding side 0 does not pay for giving up `k_fill_s0_dyn`'s confined 1-wave grid and its stream-0 TD co-residency. The clean test remains banding `k_fill_s0_dyn` itself, which is where `861d21f` already works. **A SCRIPT BUG OF MINE, and it is the one the script's own header cites:** `wait_idle` used `_gt` for its deadline while `run1` used `_gt` for the output TAG, and `sh` has no function-local scope, so every arm wrote and read `$O/<unix-timestamp>.out`. `run1`'s own parse used the same wrong name, so **every timing above is sound**; but each parent-side grep hit a file that never existed, and two self-gates reported FINDINGS that were really plumbing -- 'calibration did not run' and '--no-fill-s0-dyn did not band side 0' are both withdrawn, neither was measured. Fixed in rev 2 by giving the idle helpers `_w*` and the runner `_r*`, reproduced and confirmed in both dash and bash, plus a `need_out` guard so a missing file is reported as a plumbing failure instead of as a result. **ONE OPEN INCONSISTENCY, stated rather than smoothed: HEAD at 4096 measured 356.64 in the A/B but the port at 4096 measured 365.87 here, a 2.6% gap where the port is PROVABLY INERT** (+0.04% against the HEAD sweep's own 365.71 at that rung). So one of the two sessions carries a systematic offset of about that size, which bounds cross-session comparisons on this card; every conclusion above is within-session and unaffected. **PHASE 4, 2026-12-26 -- THE PASS CAP OF 4 IS RIGHT, AND MY HYPOTHESIS THAT IT WAS COSTING US IS REFUTED.** Interleaved, 3 rounds, 24 q, `--no-slab-calib`, relations identical (258) in all four arms and every plan and band count read back from bench's own lines: 16384 auto (banded 4) **319.51**; 16384 `--fill-passes 8` (banded 8) **331.84, +3.85%**; 8192 auto (banded 4) **332.34**; 8192 `--fill-passes 8` (banded 8) **380.03, +14.34%**. More passes LOSE at both rungs, so raising the cap is retired as a lever. THE CONTROL IS WHAT MAKES THIS READABLE: the penalty is nearly 4x larger in absolute ms (+47.69 vs +12.33 ms/q) at the rung where the cap never bound. Per added launch (slabs x 4 extra passes x 2 banded sides, so 16 added launches at 16384 and 32 at 8192) it is 0.77 ms at 16384 against 1.49 ms at 8192 -- about half -- and the simplest reading is that 16384's 2 MB -> 1 MB band crossing DOES buy a real frontier saving, on the order of 11 ms/q, which offsets part of the 8th pass's cost without covering it, while at 8192 the band already starts AT the L2/2 target so there is nothing to offset. (That split assumes an added launch costs comparably at the two rungs: an assumption, not a measurement.) **The 3.6% re-measured interleaved: -3.86% (332.34 -> 319.51), confirming phase 1's blocked-order result**, with both arms ~0.8% slower in absolute terms than phase 1 -- a same-direction session offset that leaves the delta intact. Checked while reading the output, since it prints '1 coarse bit per 256 positions' at this rung: the coarse rule caps `d` at 5 and 16384's 16 MB gate needs exactly d = 5 to reach L2/4, so that value is at the flag's ceiling but ON its target, not denied -- there is no second cap-saturation hiding at 16384. **SO THE PORT'S PLAN RULES ARE RIGHT AS WRITTEN, AND THE ONLY REMAINING LEVERS AT THE OPTIMUM ARE THE TWO STRUCTURAL ONES: `SLAB_PERF_REGIONS` = 32768 keeps `slab_make_plan` from ever offering 16384's 65536 regions, and calibration walks DOWN only.** `--slab-j 16384` remains the one-flag collection of the 3.9% **GATE SUITE ON THE SMALL-L2 CARD, 2026-12-27 -- THE PORT'S NEW PATHS ARE NOW GATED WHERE THEY ACTUALLY RUN (`work/port-a63ed08/gate_port.sh`, rented 3060, 2 MB L2).** Everything gated locally ran on 48 MB of L2, where the coarse gate is off and the pass rule gives 1 at most geometries, so those gates exercised the DERIVATION and then ran the OLD code; on 2 MB both rules engage by default. `compute-sanitizer`, 5 cases, EACH PROVING IT ENGAGED THE PATH by grepping bench's own per-side band line out of the sanitizer's own stdout -- a clean memcheck on a run that never banded is a vacuous pass, and on a big-L2 card that is exactly what you get: `memcheck` 0 errors on slabbed-banded, coarse-fold-forced-D5, gated-side0-banded (`--no-fill-s0-dyn`, the only case where the gate and the aliased walk pair meet) and oneslab-merged-rowbands (`--fill-merge`, row bands rather than region bands, the one banded path fillcheck exempts); **`racecheck` 0 hazards on the banded slabbed path, the load-bearing one, because `__restrict` was REMOVED from the aliased `walk_cur`/`walk_next` pair there and with it the aliasing would be UB**. `fillcheck.sh` all arms byte-identical; `abcheck.sh` against `8b06f79` 36 cases, 32 identical, 0 failed, 4 skipped, 0 with overflow; `tunedgate.sh` 48 of 48; `cofcheck.sh` passed; `qhcheck.sh` 12 cases, 4 skipped (input-absence: `c135` and the NFS job live in gitignored `work/`), 0 failed -- **and its two self-mutants ran**, `c143.qe` (a `k_cof_enqueue` one short, whose queue hash must differ) and `c143.qm` (a `k_scatter_sel` device count one short, whose run must refuse), so `0 failed` there is a gate that proved it can see a defect rather than one that was quiet. **0 failures, 0 not run across the whole suite.** **THE FOUR `abcheck` SKIPS WERE THE NFS@HOME I16 JOB, AND THEY WERE CLOSED ON THE 5070 THE SAME DAY IN A STRONGER FORM THAN THE RENTAL COULD HAVE GIVEN:** the job lives in gitignored `work/applyprof/` and is not on the rental, so the suite above covers the deployment job nowhere; locally, `ONLY='nfs*' NEWARGS='--fill-passes 4'` adds the flag to the PORT's runs only, against BASE's cached outputs, so `8b06f79` runs unbanded and the port runs BANDED on 48 MB of L2 where it would never choose to -- a card that chooses banding only ever compares banded against banded. `4 cases: 4 identical, 0 failed` (110,828 candidates / 2,840 relations in the largest), and a second pass adding `--fill-gate-coarse 3` likewise identical, which was needed because WITH SLABBING THE GATE IS SIZED FROM THE SLAB'S ROWS, NOT `J` (`2^16 x 8192 = 2^29` -> an 8 MB gate against an `L2/2` target of 24 MB), so the coarse layer is legitimately off at this geometry on this card and the first pass never exercised `k_gate_fold`. Engagement proved from the port's own output in both passes (`--fill-passes: side 1 fill in 4 region bands per slab`, `--fill-gate-coarse: probed first, 1 coarse bit per 32 positions`) -- and a near-miss worth keeping: the first engagement grep matched the `tuned-run:` line, which merely ECHOES the flags given, the exact vacuity `gate_port.sh` anchors against. THE THREE FAILURES IN THE SUITE'S FIRST RUN WERE ALL ENVIRONMENTAL AND NONE TOUCHED THE PORT, which is worth recording because two of them would recur for anyone gating in a fresh clone: `oracle/c194.roots1.m16` is a ~205 MB DERIVED gitignored factor-base cache, and `fillcheck`'s `c194-i16` case and `abcheck`'s `c194` case both hand it to `--fb1` with NEITHER guarding its absence (abcheck guards the NFS job via `have_nfs` and not this one), so both failed on a missing input -- `gate_port.sh` now regenerates it with `fbgen_gpu` before those stages; and `tunedgate.sh` carries no executable bit in the repo, so invoking it directly exits 126, a harness fault that read as a gate failure. |
| 84 | `--instances`: N concurrent pipelines on one GPU (from `greg/main` `120247f`, `9086940`) | wide GPU on small jobs | **open, low priority, planned 2026-12-21 (`UPSTREAM_PORT_PLAN.md`).** Splits a band across N threads/pipelines on one card (~1,600+ lines; untimed on latest base). Also noted from `greg/main` `974768a`: `CF_LMIN=2` (64-bit PTX cofactor arithmetic) was tested on this base and is **slower** — do not build . **OWED BY ROW 81 (2026-12-31): `pipe_inst_reserve()` must be restored in `--sym`'s VRAM check when this lands** -- the `--sym` port removed that call because the function does not exist here, and left a comment at the site (`pipeline.cuh` ~:5094); without it the check hands one instance memory another has reserved |
| 85 | Scheduling round from `work/profile-20261230/`: Row 76's `rk_nb` bound, `k_scan_pass2` at 256 threads, and `k_apply_ovf_dense`'s grid | local GPU (`schedcheck.sh`, `xftest`, 10-rep interleaved A/B + grid sweep) | **MEASURED & GATED 2026-12-30 (finding 194; output-identical, relations byte-identical across all 200 A/B runs; NOT yet committed or installed).** Three items, one kept, one neutral, one **refuted and reverted**. (1) Row 76's `rk_nb <= 1024` is neither `d_bsum`'s capacity (`C.nb = 4 * rk_nb`) nor a limit of `k_scan_pass2`, and it disabled Row 76 -- and `skip_sync` with it -- for every 1-slab plan at `xmax >= 2^29`; `c183` paid `7.83 ms/q (max 10.19)` in `cudaStreamSynchronize(0)`. Window is exactly ONE auto-ladder rung (`I15/J14 = 2^29`: `rk_nb` 2048; `2^28` lands on 1024 and passed, `2^30` slabs -- off by one rung), and the gain **holds with startup calibration on** (checked separately, since the A/B arms ran `--no-slab-calib`): `slabcal` keeps 1 slab 6/6 at this rung, and the calibrated paired A/B gives **+3.78%, 5/5**. An earlier note here claimed the rung was unstable; that was an artifact of probing with `--nq 2`, which starves calibration to 2 of its 4 q (`nq_max = nqprobe`) and reverses the 1-vs-2 comparison -- **never inspect a calibrated plan with a probe-length run**. Bounding on `C.nb`: **`c183` +4.02%** (`23.675 -> 22.760` ms/q, 10/10, CI `[+0.850, +0.935]`), no-op elsewhere. (2) `k_scan_pass2` `<<<1, 1024>>>` did not fit the 512 thr/SM Row 64 leaves free for stream-0 TD co-residency; rewritten as 256 threads x one `uint4` with warp-shuffle scans (4 barriers/chunk, was 22). `+0.78%` `AS276_I17` (9/10), `+0.29%` `c183` (8/10) -- **below this round's noise floor, treat as neutral**; kept as free and structurally correct. Seven launch sites; `__launch_bounds__(TD_SCAN2_THREADS)` makes a stale 1024-wide launch FAIL rather than overrun `s_warp` by 24 words. (3) One resident wave (144) for `k_apply_ovf_dense` **cost `snfs301` -3.87%** (`-4.010` ms/q, **0/10**) and gained nothing: swept vs 1024, `snfs301` `144` **+3.75%** / `2048` `-0.29%` / `4096` `-0.33%`, `AS1560` `144` `+0.32%` / `2048` `+0.64%` / `4096` `+1.29%` -- **1024 is the optimum of both curves, reverted**, sweep recorded at the launch site. **Method: a same-stream gap is not wall time** -- the `7.83 ms/q` host sync bought `0.9 ms/q` (8.7x overstatement) and the 2.03-6.25 ms/q device gaps bought **zero**; and a provable no-op arm (`AS1560` `#1`, `rk_nb` 512) measured `-0.81%` **with a CI excluding zero**, so nothing under ~1% from a 10-rep run on this card is claimable. **`/code-review xhigh` 2026-12-30: 2 important + 9 nits, all fixed** -- the `PIPE_TEST_RK_NB_MAX` hook accepted `v >= 0`, so an exported-but-empty or typo'd variable (`atol("") == 0`) set the cap to 0 and silently switched row 76 and `skip_sync` back off (now `v > 0`, verified: unset/``/`none`/`0` all leave row 76 ON, only `1024` disables it); `schedcheck.sh` is still UNTRACKED while its Makefile target is not, so `make schedcheck` would exit 127 for anyone who pulls (**Kyle to `git add`**); five of six gate identity arms compared a run against itself, so each job now carries its own base-arm cap and three are real differentials; `__launch_bounds__` rejects only over-WIDE launches, so the kernel now `__trap()`s on a narrow one (NOT exercised -- `__trap()` destroys the context, so it needs a child process); plus the revert's orphan comments, `.PHONY`, cached `getenv`, table-derived test bounds, and element-vs-case counting. Gates: `abcheck` vs the HEAD baseline **43/43 identical, 0 failed** (incl. `c183.concurrent`, unproven since Row 82), `cofcheck` (incl. `sparse-apply overflow fallback`, the path the reverted grid touched), `fillcheck`, `tunedgate` 48/48, `schedcheck.sh` 17/17 (fails correctly when `#1` is reverted, 4 checks), `xfcheck` 13/13 incl. a 342,050-comparison device scan test (6/6 mutants caught), `mulcheck`/`tunedcheck`/`slabcheck`/`fillrulecheck`/`stopcheck`/`ckptcheck`/`runlogcheck`/`autoparamcheck`/`jobcheck` -- **0 failures anywhere**. Built `GPU_ARCH=120` (local policy 2026-12-30: this tree's binary only ever runs on Kyle's own sm_120 card, so the 6-target fat build is a PRE-HANDOFF step for Greg, not a local one -- and it is the only thing that catches arch-conditional code, cf. the sm_75/sm_80 co-residency note in `td.cuh`). `qhcheck` run 2026-12-30 on the tree carrying this plus Row 86: **16 cases, 0 skipped, 0 failed**, with its own `qe` (hash must differ) and `qm` (run must be refused, exit 255) controls both firing. Committed `91c905f` (`schedcheck.sh` tracked) and installed as `716e5ae5`. |
| 86 | Record scans skip regions with no two-sided survivor (`d_sum` early-out, review item 3a of Row 85) | local GPU (`schedcheck.sh` 3rd arm, 6-rep interleaved A/B) | **DONE, COMMITTED & INSTALLED 2026-12-31 (finding 195; OUTPUT-IDENTICAL; committed `ad70699`, shipped inside the installed `0b3af03a92cd4694`).** `k_record_scan`/`k_record_scan_u2` streamed every bucket record and tested one `two` bit each; `ncu` put the u2 kernel at **88.1% of DRAM peak, 591.56 GB/s** on snfs301's 99.2%-busy critical stream, and a region with no two-sided survivor cannot produce a pair. `C.d_sum` already answers that and is already ordered: under `fuse_prep` **k_intersect_bitmap writes it** (`bench_kernels.cu:3495`) ahead of `eb`, which the scan's stream waits on, and it is an EXACT OR-summary of the bits tested -- `2^(log_region-11)` whole words a region, 8 words / 32 B / one L2 sector at `--region 14`, hot from the intersect. NULL below `--region 11` (a region is then less than one word). **`9m5_685L` (NFS@Home cuda-queue WU 38, quartic SNFS, sieved on its dominant rational side) `45.490 -> 44.850` ms/q = +1.21%, 6/6, CI `[+0.325, +0.730]`, scan -37.0%** -- the representative number. snfs301 gives +2.39% at `--sq-side 1` but only **+0.31%** (6/6, CI `[+0.160, +0.570]`) at `--sq-side 0`, which is how its job file says it was really sieved, so the first pass of this row overstated it 8x by measuring the wrong special-q side. A low-degree poly keeps side 1 permissive without q's help (quartic `-24.3` vs sextic `+28.8` at `--sq-side 0`), which is why quartics gain and sextics mostly do not; production config (calibration on) separates completely, `96.71-97.83` vs `99.25-101.57`. Neutral elsewhere: `c194` +0.02%, `nfs` +0.11%, `c135` +0.25%. Skip share, now REPORTED from a third `rscan` word so an early-out that never fires cannot pass as one: snfs301 **63.5%**, c194 29.4%, c135 17.0%, c183 15.4%/9.9%, c147 8.0%. Words ordered `{pairs, skipped, index overflow}` so the scan's two are adjacent and clear in ONE 8-byte memset, the fill's `[2]` (cleared in `pipe_side_sieve_issue`, `pipeline.cuh:1514`, on the sieve stream) out of range by construction. **Method: the critical stream's occupancy is the lever, not a kernel's gap or its solo share** ([finding 199](RESULTS.md#finding-199--the-2026-12-31-re-profile-the-critical-streams-occupancy-is-the-lever-overlap-was-never-free-and---sym-turns-a-75-overlapped-pipeline-into-a-64-serial-one) refines this) -- Row 85's two scheduling items bought 0 wall from 2.03-6.25 ms/q gaps, this removes DRAM traffic on the critical stream and keeps all of it; rank a profile's leads by that, not gap size. Gates: `schedcheck.sh` (3 arms, now 7 jobs -- WU 38 added as the only rational-dominant, only `--sq-side 0`, only non-monic (`Y1 = -5^68`) and only degree-4 row, tracked in oracle/ with its provenance in oracle/README.md; a kernel skipping half the NON-empty regions is caught on all 6), `xfcheck`, `abcheck` vs the installed `716e5ae5`, `cofcheck`, `fillcheck`, `tunedgate`. `qhcheck` 16 cases / 0 failed (its own `qe` hash and `qm` refusal controls both fired). Built `GPU_ARCH=120`. |
| 87 | `--sparse-apply` at logI 17 by half-row chunking (profile item 4.1 of `work/profile-20261230/`, closes [finding 194](RESULTS.md#finding-194--three-scheduling-changes-measured-row-76s-own-rk_nb--1024-guard-switched-row-76-off-one-resident-wave-is-the-wrong-grid-for-k_apply_ovf_dense-and-a-same-stream-gap-is-not-wall-time)'s "logI 17 loses `--sparse-apply` entirely") | local GPU (5070, sm_120) | **DONE, MEASURED & GATED 2026-12-31 (finding 196).** A half-row at logI 17 is bit-for-bit an I16 row (2048 gate words, 65,536 columns, 4 regions at `--region 14`), so `k_apply_sparse` gained a `LOG_NHALF` template parameter and runs its proven geometry twice per row instead of widening `s_gate`/`s_rank` -- which compiles, costs a third of occupancy, and **silently truncates `s_buf.pos` (uint16) past column 65535**. The chunked instance is **32,160 B / 40 registers, the same 3 blocks of 512 threads per SM as logI 16**. **5 paired reps, `XDG_CONFIG_HOME=/nonexistent`:** `oracle/2_2742L.job` (octic, own I17/J15) 257.56 -> 204.62 ms/q **+20.55%** (5/5, +19.64..+21.37); `oracle/AS276.job` at I17 (deg 5) 271.52 -> 224.41 **+17.36%** (5/5, +15.08..+18.62). **Flips a card default** -- the shape test is built from `SPARSE_APPLY_LOGI_MAX`, so logI 17 is now sparse by default on sm_86/89/90/120, which matters because **logI 17 is 19.9% of all relations the cuda queue has ever collected** (13.36B of 67.15B) and all four active WUs are I17. **Three bugs, all derived off the row count:** Phase 3's `rpr` (loud, illegal access), `ovf_frac`'s chunk-over-row denominator (**silent** -- byte-identical relations, run quietly reverts to dense), and `k_apply_ovf_dense` computing the same shift twice (**invisible to output identity**; a mutant PASSED both new arms, now collapsed to one `rshift` so the class is unwritable). Gates: two new `cofcheck.sh` logI-17 arms, mutation-proven COMPLEMENTARY (Phase-3 mutant fails identity only; queue-id mutant fails overflow only), both asserting `1 chunk/block` so a refused shape cannot pass as "identical to dense"; 279/1024 chunks forced to fall back; `abcheck` 43/43 identical vs installed `716e5ae5`, `schedcheck` 28/28, `cofcheck`/`fillcheck` clean. `static_assert`s now stop `SPARSE_APPLY_LOGI_MAX > 17` and chunked 2-row at the BUILD |
| 90 | Cut `k_apply_sparse`'s FMA instruction count: it is COMPUTE-bound, so fewer instructions is the only lever that moves it | local GPU (`ncu` instruction mix, then a paired A/B on `2_2742L`) | **PROPOSED 2027-01-02 ([finding 203](RESULTS.md#finding-203--a-constraint-map-of-the-five-major-kernels-the-fills-are-memory-bound-and-the-applies-are-compute-bound-which-is-why-overlapping-them-works-and-which-splits-the-optimisation-advice-in-two), named as the next lever by [finding 202](RESULTS.md#finding-202--the-row-88-mechanism-confirmed-at-16-slabs-and-stronger-than-at-8-fill-solo-231---29---sym-now-worth--263-and-the-packed-snapshot-is-100-hidden-in-both-arms-which-kills-the-it-helped-the-control-too-theory)).** The constraint map puts `k_apply_sparse` at **Compute (SM) 73.3% with DRAM 13.5%** and `k_apply` at **74.4% / 16.8%**, both topped by the FMA pipeline (59.8% / 66.5%) at IPC ~2.9. They are not waiting on memory, so staging, coalescing and cache work cannot help them -- only issuing fewer instructions can. That is the OPPOSITE of the advice for the fills, which sit at 75-79% L2 (hence the split in finding 203). Both applies run on **stream 15, the binding stream** (94.0% busy in the 16-slab `sym_sfa` trace), so unlike `k_fill_atomic` on stream 16 a win here can reach the wall. **Not yet started, and the instruction mix is not yet captured**: `work/profile-16slab/ncu_all.sh` takes only SpeedOfLight / ComputeWorkloadAnalysis / Occupancy, and pipes each through `head -18`, so no per-instruction or source-correlated data exists for it yet. Per-source-line attribution needs a native-Linux host (PC sampling is unavailable under WSL2). **Caveat from the same finding:** `--sparse-apply` is relation-affecting in neither direction here -- it is exact -- so this is a pure instruction-count exercise, gated by `abcheck` byte-identity. |
| 89 | Pack `--sym`'s walk snapshot to 32 bits, so the orbit snapshot stops crowding `--slab-fill-ahead` out of the largest geometries | local GPU (`cofcheck` new wide-walk arm, `abcheck` vs the installed `c703764a`, 3-geometry A/B) | **DONE, MEASURED & GATED 2027-01-01 ([finding 201](RESULTS.md#finding-201--packing---syms-walk-snapshot-to-32-bits-unlocks-the-ahead-fill-at-233-015----781-and-the-saving-per-hidden-fill-is-a-constant-26-28-ms-across-4-8-and-16-slabs); built `e683cb05`, `GPU_ARCH=120`; NOT YET COMMITTED).** `sym_walk` was `nslab x nfb x sizeof(walk_t)` and `walk_t` is 8 B whenever `I*J > PL_COMPACT_END = 2^31` -- **every geometry at 8 slabs and up**, not just 16. **RESULT: 2^33 goes `+0.15% -> -7.81%`** (16 slabs, `252.64 -> 232.92` ms/q, **112 ahead fills = 8 leaders x (16-2)**, relations byte-identical) because the snapshot falls `3.54 -> 2.27 GB` and row 88's VRAM guard flips from `5.53 > 5.42` (declines) to `4.26 <= 5.42` (grants). Steady state is **11.13 GB of 11.91 WITH the ahead fill on**, against 11.17 GB without it before. **8 slabs gained 0.43 GB of headroom** (snapshot `1.77 -> 1.14`, free `0.90 -> 1.33`) on a geometry that already fit, which matters more for the >= 9 GB queue cards than the 2^33 number does. **Exactness, not tolerated truncation:** `plattice.cuh` states that a slab-local `x` is below 2^31; the 64-bit width is for `pl_next64`'s ADVANCE (its increment can exceed 2^32 at any logI), not the value, and the only consumer tests `x >= xmax` with `xmax <= 2^29`, so clamping everything at or above `UINT32_MAX` preserves both the early return and the start position. Proved on the host over **2718 cases, 0 mismatches, 880 proceeding, truncating control breaks 648**. **Per hidden fill the saving is a constant `2.74 / 2.62 / 2.82` ms at 4 / 8 / 16 slabs** -- one binary, one session, a 4x span -- which is the clean form of the comparison finding 200 withdrew, and it holds because the planner targets a constant 2^29 positions per slab. **Both arms got faster at 8 slabs so the off-vs-on gap NARROWED (`-7.24% -> -6.03%`) while the job improved**: the snapshot is `--sym`'s, not sfa's, so it shrinks in the control too -- judge this by absolute wall and VRAM, not by the gap. 4 slabs is COMPACT, where the pack is a memcpy, and did not move. **THE GATE HAD A HOLE EXACTLY WHERE THE NEW CODE LIVES:** every pre-existing `--sym` arm runs 2^31, which is `<= PL_COMPACT_END`, so `walk_t` was already 4 B there and the copy a memcpy -- the arm even asserts "it reached COMPACT", and `k_sym_walk_pack` was covered by nothing. The new arm forces the wide path at that cheap geometry via `PIPE_TEST_WIDE_WALK=1` and demands byte-identity against BOTH `--sym-no-reuse` and the COMPACT run, asserting `walk state: wide` present and `compact` absent. Gates: `cofcheck` **127 PASS / 0 FAIL** (new arm: `wide walk, 4 slabs, 1 shared, 206 relations, == no-reuse AND == compact`), `abcheck` vs `c703764a` **43/43 identical** (the resieve kernels were retyped, so every job is at risk, not only `--sym`). `k_resieve_scatter_coarse<4,1,0,uint32_t>` is **40 regs / 0 spills**, identical to the 64-bit instantiation, so `__launch_bounds__(512,3)` holds. **FAT BUILD DONE 2027-01-01:** `GPU_ARCH=all` on CUDA 13.5 clean (82.5 s, 41.8 MB, `cuobjdump` confirms all six of `sm_75 sm_80 sm_86 sm_89 sm_90 sm_120`), and `GPU_ARCH=full` on the **CUDA 12.8.93 also installed on this box** clean as well (eleven targets `sm_50..sm_120`, deprecation warnings only). sm_75 drops the `.minnctapersm` half of `__launch_bounds__(512, 3)` (1536 > Turing's 1024 threads/SM) with a warning per affected kernel that **only a fat build ever prints**, but registers still land on 40 with 0 spills there, same as sm_86 and sm_120 -- so the occupancy assumption carries to the oldest shipped arch. The measured `083d9e65` binary was restored afterwards and re-verified by hash. **Owed:** commit; and the VRAM guard still reads `cudaMemGetInfo` ONCE at startup, so a transient desktop peak (this box has been seen at 4408 MiB) can stand the ahead fill down for a whole run -- it declines safely, but the decision is a point sample and the banner is the only evidence of which way it went. |
| 88 | Let `--sym` keep `--slab-fill-ahead`: give the surviving algebraic fills their own stream again | local GPU (`cofcheck` row-88 identity arm, `symcheck`, `fillcheck`, `abcheck`; then a paired A/B on `oct2742`, `2_2742L`) | **DONE & INSTALLED 2027-01-01 (`c703764a`, `GPU_ARCH=120`; committed `eb5db9b`). MEASURED ACROSS FOUR SHIPPING GEOMETRIES: 2 slabs +0.41%, 4 slabs (`I16e`, no -J) **-5.55%**, 8 slabs (`I16e -J 16`) **-7.24%**, 16 slabs (`I17e`) +0.15% because the VRAM guard correctly stands sfa down. Relations byte-identical within every job. THE USEFUL RANGE IS 4 AND 8 SLABS; -7.24% IS THE TOP OF IT, NOT A TYPICAL FIGURE.** The slab count is set by AREA `I x J` against a 2^29-position target (`slab.h` `slab_perf_jmax`), NOT by `logI` -- both the 8-slab and one 2-slab arm are logI 17. At 1 slab (`I14e`, `I15e` without `-J`) `slab_plan.enabled` is false and the feature does not exist. **The VRAM guard added for review finding 3 FIRED at 16 slabs and was right to:** `--sym`'s snapshot is 3.54 GB there, sfa wants 0.99 GB more, `0.99 + 3.54 + 2 x 0.5 = 5.53 > 5.42 GB free`, and `--sym` alone already ends that run at 11.17 GB of 11.91 -- so the pre-review ordering would have taken ~5% and lost ~23%. On the >= 9 GB queue cards the cutover comes EARLIER than 16 slabs (the 8-slab run is already at 11.01 GB here); check the banner per card. Saving is **~3.2-3.6 ms per hidden fill** and the planner targets a constant 2^29 positions per slab, so that constant is geometry-independent and can size an unrun geometry (see [finding 200](RESULTS.md#finding-200--row-88-verified-at-the-stream-level-st16-is-back-side-1-fill-went-227-solo-to-58-and-the-st15-budget-closes-to-17-the-prediction-was-right-the--724-beat-it-story-was-measurement-overhead-not-a-better-mechanism) for why this is not the withdrawn per-fill claim). Two defects found by the first run and nine by `/code-review xhigh`, all fixed BEFORE the measurement. The earlier -7.64% measured `ad0c1038`, a binary the review superseded; it is kept below only as the estimate's audit trail. (sized by [finding 199](RESULTS.md#finding-199--the-2026-12-31-re-profile-the-critical-streams-occupancy-is-the-lever-overlap-was-never-free-and---sym-turns-a-75-overlapped-pipeline-into-a-64-serial-one)). **Why it was blocked and why it no longer is:** `--sym` stood `--slab-fill-ahead` down, so on a symmetric job **`st16` does not exist** — the side-1 fill is issued on `st15` with apply and goes from 0.0% solo to **22.6% solo (93% of its own duration)**, and the pipeline inverts from 75.5% two-kernel / 2.04x summed-per-wall to **63.8% single-kernel / 1.34x**. The blocker was one specific thing, not the whole feature: under `--slab-fill-ahead` a slab's side-1 issue is APPLY-ONLY, and an apply-only issue jumps straight to `apply:`, **past the walk-cursor copy** that a follower replays from — so followers would replay slabs 1..nslab-1 from whatever the previous leader left in the snapshot slice. **Fix:** the ahead fill takes the copy itself, since it *is* that slab's fill; `Sx.walk_cur` is already the right source (the turn promotes slab `sl`'s cursors into `S1.walk_next` at slab `sl-1`'s issue point), and `pipe_side_sieve_issue` copies from the side it is handed. Ordering is by construction, not luck: the fill-only path records `fa_t1[w]` AFTER the copy, and slab `sl`'s apply waits on that event, so the entire follower q is behind it. **Scope, deliberately narrow:** only the WITHIN-q ahead fill. The across-q variant (`slab_fill_ahead_next_q`) stays off under `--sym` — for a follower it issues a side-1 transform and fill nothing ever applies, leaving `sfa_next` set for an issue that never comes and tripping `issue_side1`'s q-sequence guard at the next leader; for a new leader it would need slab 0's snapshot written a whole q early against a `sym_q`/`sym_rho` still naming the previous orbit. Keeping it off also keeps `sfa_pre` clear under `--sym`, so `pside_rotate_walk_sfa_q` never runs beside the q-boundary follower test — one whole interaction that then does not exist. Cost: each leader's slabs 0 AND 1 fill inline (slab 1's because of review finding 1 below), so **2 of `nslab` side-1 fills stay unhidden** (2 of 8 on the profiled jobs; 2 of 2, i.e. the whole feature, at the minimum slabbed plan); lifting slab 0's across-q case is the remainder of this row. **`--fill-ahead` and `--fill-concurrent` stay refused**, for two different reasons now spelled out in the code: `--fill-ahead` rotates side 1's transform SET at the q boundary (`next_set`/`use_set` ignores the follower test `pside_swap_alt` carries), and `--fill-concurrent` issues side 0 before side 1's bitmap exists. **VRAM ORDER IS A REAL RISK:** `--sym`'s grant is taken AFTER `--slab-fill-ahead`'s second bucket array and `walk_x`, and `--sym` declines itself rather than failing — so on a card tight enough for only one, the card keeps the SMALLER win. `--sym` is worth ~17% and sfa's second array is ~1 GB at I16 against `sym_walk`'s `nslab x nfb x 4`. Check the banner on the biggest queue jobs; reordering the two grants may be the right follow-up. **Gate written before measuring, because the failure is silent** (wrong resieve, no error, no bad exit status, only different relations): `cofcheck`'s arm runs `--sym --no-slab-fill-ahead` against `--sym --slab-fill-ahead` and demands **byte-identical** relation files, plus `>1` slab, `shared>0`, both banners and the within-q line, so it cannot pass by running one configuration twice or with nothing shared. The saved-tuning arm flips from "applied+suppressed" to "applied+ACTIVE and still byte-identical". Estimated **-14%** (apply re-inflating 1.48x under restored co-residency) to **-26%** (upper bound) — proportionality off one profile, NOT a measurement. **MEASURED (quick arm, installed-config `--logI 17 --region 14 --J 32768 --nq 16`, `XDG_CONFIG_HOME=/nonexistent --no-tuned --no-slab-calib`, 2 interleaved reps):** `--sym --no-slab-fill-ahead` **131.92** ms/q vs `--sym --slab-fill-ahead` **121.84** = **-7.64%** (`+8.89%`, `+6.38%`), **1907 relations in all four runs**. Baseline fidelity checked first, per [measure-the-production-path]: the 131.92 reproduces finding 199's profiled 133.79 to 1.4% (the profile ran under `nsys`), so this is the same configuration the estimate was built on. **THE ESTIMATE WAS ~2x OPTIMISTIC AND THE MECHANISM WAS RIGHT** -- worth separating. -14% came from moving 30.6 ms/q off `st15`; it should have (a) moved only 7/8 of it, since each leader's slab 0 still fills inline, and (b) applied the measured 1.48x re-inflation to the WHOLE apply, not a share of it. Doing both: `-24.6 (fill leaves st15) + 14.0 (apply re-inflates) = -10.6 ms/q` against a **measured -10.08**. So finding 199's 1.48x co-residency figure predicts this A/B to 5%, and the arithmetic that turned it into -14% was the error, not the model. Re-derive the orbit-4 and other-job cases from the corrected form before quoting them. **DEFECT FOUND BY THE FIRST RUN, FIXED IN SOURCE:** the band report read **7 ahead fills of 8 slabs where 3 ran** (1 leader x (4-1)). `sv_sfa` is assigned ONLY in `issue_side1`, which a follower never calls, so it stayed stale from the leader's last slab and every follower slab both counted an ahead fill that was not its own and re-timed the leader's last fill into `side-1 fill ahead`. Relations are untouched -- which is exactly why the identity arm passed either way -- but every number was wrong. Reset to -1 in both follower branches. Unreachable before this row: only `--sym` makes a q that issues no side 1, and `--sym` forbade `--slab-fill-ahead`. **The A/B binary above PREDATES this fix**; it is accounting-only (the wall clock is timed independently of the stage attribution) so the -7.64% stands, but rebuild before the full gates. **Gate strengthened in response:** `cofcheck` now also asserts the ahead-fill count equals `leaders x (nslab - 2)` (it was `nslab - 1` until review finding 1 narrowed the scope), derived rather than eyeballed -- which catches both this over-count and the converse an identity test structurally cannot see, an ahead fill that silently stopped running (identical to "sfa off" by construction). **CODE REVIEW (xhigh) 2027-01-01: 9 findings, ALL LEGITIMATE, ALL FIXED; one was a silent wrong-relations hole the gate AND the A/B both missed by construction.** (1) **`nslab == 2` corrupted every follower's last slab.** Slab 0 is issued from the PREVIOUS q's last slab, so `slab_fill_ahead(1)` wrote snapshot slice 1 while the running q might be a follower whose slice 1 is live -- and at 2 slabs that slice is its LAST slab's, whose `pipe_td_perq` the host has not enqueued yet, on the legacy stream, against an `st_sfa` created `cudaStreamNonBlocking`. No event can order the two because one side does not exist yet. Verified end to end before fixing. `nslab == 2` is the MINIMUM slabbed plan, and the 4-slab gate and 8-slab A/B both miss it because there slice 1 is never the last slab's -- the same blind spot twice. Fixed by not issuing the ahead fill at `sl == 0` under `--sym` (so slabs 0 AND 1 fill inline, `nslab - 2` run ahead), plus a conditional `etd` wait before the snapshot-bearing copy, since `S1.ev[2]` is stale for a follower exactly as `sv_sfa` was. A 2-slab `cofcheck` arm now covers it. **This is the second instance of one pattern -- loop-carried sfa state that a follower never updates because it never calls `issue_side1`** (`sv_sfa`, then `S1.ev[2]`); treat any other such state as suspect. (2) **The gate could never pass, so the feature was effectively ungated despite the gate being written first.** It asserted `--slab-fill-ahead: off` in the control arm, but with the flag explicit and both `slab_fill_default` and `slab_fill_saved` at 0, all three banner branches are skipped and only a `runlog_note` runs -- nothing reaches stdout. The evidence was in my own first run and I checked only the `on` side. Now asserts the negative. (3) **The VRAM inversion is now GUARDED, not just documented:** `--slab-fill-ahead`'s grant prices `--sym`'s claim and stands down in its favour, so a card that fits one keeps the -16.9% rather than the smaller win. (4) `--help` still said `--sym` turns `--slab-fill-ahead` off -- shipped user-facing text, corrected. (5) a `bench_main` comment still described the deleted guard. (6) the granted-sfa banner claimed across-q work that no longer runs; made conditional, and kept inside the `.*` that `tune.sh:570` and `tunedgate.sh` (139/147/155/157) match -- **I first claimed that banner was unparsed, which was wrong: I had truncated the grep at 5 lines.** (7) the ETA comment and STATUS said the console prints no ETA field; it prints `ETA inf`. (8) pre-existing: the saved-tuning arm's bench run lacked `\|\| ...` under `set -e`, so its `rc` row was unreachable -- fixed with `\|\| sy2rc=$?`, NOT `\|\| true`, which would have made the rc assertion pass for every failure. (9) the ahead-fill count is now a ceiling plus a no-skip check, since a soft skip legitimately lowers it. **RE-MEASURED ON `c703764a` AFTER THE REVIEW** (`work/row88-gates/ab_r88.sh`, 3 interleaved rounds, order rotated, `XDG_CONFIG_HOME=/nonexistent --no-tuned --no-slab-calib`, each run's `tuned: none` asserted, Windows GPU-Engine counter sampled before each run): **8 slabs (`--J 32768`): `133.90 -> 124.21` ms/q = `-7.24%`**, the three off runs (132.71 / 134.23 / 134.76) and the three on runs (124.01 / 123.99 / 124.62) **not overlapping at all**; 48 ahead fills = 8 leaders x (8-2), exactly the derived count; **1907 relations, byte-identical in all 6 runs.** **2 slabs (`--J 8192`, same logI 17 so the plan is the only difference): `39.37 -> 39.53` = `+0.41%`, 0 ahead fills, 937 relations byte-identical** -- the feature correctly does nothing, which is what review finding 1 demands. **PROFILED AT THE STREAM LEVEL AFTERWARDS ([finding 200](RESULTS.md#finding-200--row-88-verified-at-the-stream-level-st16-is-back-side-1-fill-went-227-solo-to-58-and-the-st15-budget-closes-to-17-the-prediction-was-right-the--724-beat-it-story-was-measurement-overhead-not-a-better-mechanism)), and the mechanism is confirmed directly:** `st16` is back at 34.0% busy / 39.38 ms/q, side-1 fill went from **28.075 ms/q solo (22.7% of wall, 7.0% overlapped) to 6.730 solo (5.8%, 85.5% overlapped)**, and `st15` fell `115.51 -> 107.79` ms/q. The `-21.1 + 14.0 = -7.1 ms/q` prediction was RIGHT: the measured budget is `-21.34 (fill leaves) + 10.24 (apply) + 3.52 (sparse) = -7.59` against `st15`'s measured `-7.72`, closing to 1.7%. **I FIRST WROTE THAT THE -7.24% BEAT THE PREDICTION BECAUSE SLAB 0 WAS THE CHEAPEST FILL TO LOSE; THAT IS WITHDRAWN.** The model is only 7% light against the TRACED wall (`-7.62`) and 27% light solely against the untraced A/B (`-9.69`); `nsys` costs the concurrent arm `+1.32 ms/q` (outside its A/B spread) and the serial arm nothing (inside its spread), which with run-to-run variation accounts for the residual. The per-fill `2.88 -> 3.23` ms figures are withdrawn too -- they compared two A/Bs on different binaries in different sessions as if the difference were mechanistic. `--sym` is now worth **-23.2%** (163.50 `--no-sym` against 125.53), up from -17.8%, because the two features finally stack. Next lever on this job class is `k_apply_sparse` (9.790 ms/q solo, 8.5%), not fill and not dense apply. **GATES, all on `c703764a`:** `cofcheck` **126 PASS / 0 FAIL** (all four `--sym` arms, including the new 2-slab arm: `2 slabs, 2 shared, 0 ahead fills, 305 relations, sfa on == sfa off`), `symcheck` **5 PASS / 0 FAIL** (both controls fired), `fillcheck` **6 jobs all byte-identical**, `schedcheck` **28/28** (coverage arms confirm 3 real differentials), `tunedgate` **48/48** (the four sfa banner parse sites all still match -- they run on c183, non-symmetric, where the conditional clause is unchanged), `abcheck` vs the installed `0b3af03a` **43 cases, 43 identical, 0 failed, 0 skipped, 0 overflow warnings** (the ETA change is display-only, so identity was the expected result). **One gate defect fixed in passing:** `cofcheck`'s PASS line printed `(= N leader x nslab-1)` while the assertion beside it correctly used `nslab - 2`, and one of the two comment blocks above it still described the pre-fix scope -- a gate that reports a formula it does not check is how the next such bug hides. |

**On (6).** The barrier keeps `k_cof_enqueue`'s device work inside the
host-timed `tm.cofac` bucket. Removing it could overlap only the small enqueue
tail against later host preparation -- it cannot reclaim the 0.583 ms
`k_cof_enqueue -> k_transform` gap, which *starts* after that kernel finishes
and is the q boundary with the GPU already empty. Not worth disturbing the
accounting.

**On (50): the build finding 159 prices, for whoever writes it.** Fill ahead
on plans of several slabs per q. Within a q, slab n+1's side-1 fill runs
beside slab n's side-1 apply. Written from the probe and a read of
`pipeline.cuh`, not from a prototype. Read against the code the same day
before the build started: item 4, the launch rule on going first, the
trial division and the 5/7 skip below are corrected or added then.

*Built the same day, within a q (finding 160):* `--slab-fill-ahead`, opt-in.
−7.2% on this job, above the 6-7% expected. Trial division did move (its
wall 100 -> 84 ms/q, rank scan doubled, classify a third), but the gain
was not lost to it. Three departures from the note: the grid is 512 x 32,
not 768 (512 beat 768 by 1.2-1.9 ms/q in every round: from 384 up the fill
finishes inside a slab and the wall follows the apply's total, which grows
with the fill's share of each SM, so the right grid is a count of slots per
SM and 512 is tuned for 48); there is no hold, so the fill is released
~50 us after the apply starts; and the 5/7 skip stays on, worth 2 ms/q
beside the option too. The q boundary (*Then the q boundary*, below) is the
next stage, not built: take one trace first (finding 160, "Trial division
moved"), and build it as one mechanism with the one-slab `--fill-ahead`,
its release on a "workspace free" event of its own.

*The chain.* Today `st_sv` carries, per slab, side 1's fill and apply, side
0's fill and apply, then that slab's intersection and record scan, then the
next slab (`issue_ahead`). In the build, at the point where slab n+1 is
issued:

- side 1's apply for slab n+1 goes on `st_sv`, waiting on its ahead fill's end
  event, as `PIPE_PART_APPLY` waits on `fa_t1` now;
- slab n+2's side-1 fill goes on the ahead stream into the other workspace
  (`PIPE_PART_FILL`), released by an event recorded on `st_sv` immediately
  ahead of that apply's launch;
- side 0's fill and apply for slab n+1 follow on `st_sv` as now, into slab
  n+1's workspace.

A q's first slab fills serially as today and its last slab issues no ahead
fill, until the q boundary is done (below).

*What it needs.*

1. **A second bucket workspace**, owned per slab where the one-slab
   `--fill-ahead` owns one per q (`ws[2]`, `use_ws`, `ws_free`). The ahead
   fill writes the workspace slab n used, so slab n's record scan must be
   done with it. It is queued on `st_sv` ahead of slab n+1's apply, so a
   release tied to that apply is behind it; state it with an event as
   `ws_free` does. 0.90 GB at I16.
2. **A fourth side-1 walk-cursor buffer.** Live at once: slab n's starting
   cursors (its trial division's resieve), slab n+1's, slab n+2's (the ahead
   fill's input) and the ahead fill's output. `pside_rotate_walk` turns
   three. 8 B an entry, 0.13 GB at I16. Side 0's are unchanged.
3. **Nothing else.** One survivor bitmap a side still (the apply for slab n+1
   runs after slab n's intersection in `st_sv`'s order), side 0's record
   index untouched, no transform set added within a q.
4. **No row tier at I16.** `--fill-rows` defaults to 0 above logI 15
   (`bench_main.cu`), so the slabbed plans this is for (the NFS@Home I16
   job, C194, SNFS-301) launch only the walk, `k_fill_atomic`, which is what
   the probe duplicated. Only an explicit `--fill-rows` on a slabbed plan
   puts `k_fill_rows` and `k_rows_walk_next` into the ahead fill, unmeasured
   beside the apply. (Corrected 2026-11-14; this item first said the row
   tier went with every ahead fill.)

*The ahead fill's launch.* Each of these is a measured way to lose:

- **Greatest priority, on a stream of its own** (as `st_rs`). At default
  priority it waits behind the apply's undispatched blocks: +38 to +40 ms/q
  for the extra fill against +29 serial (finding 158).
- **768 x 32 for the walk, not `fblocks`.** At 4608 blocks it holds every
  block slot and the apply stops (finding 148). 576 is no better than 768.
- **Not on the card before the apply.** Release it when the kernel ahead of
  the apply on `st_sv` ends, not earlier. An event recorded on `st_sv` just
  ahead of the apply does this by itself: the apply follows in stream order
  (~3.5 us) and the fill's wait on another stream's event costs ~51 us
  (finding 133), ovl768's order, which is the one the 10.5 ms/q was measured
  on. The case against going first is weaker than this note first said. In
  dly768's six launches with the fill placed first, the apply was kept off
  for the fill's whole life, but finding 159 did not separate that from its
  wait kernel overrunning. In head768 the fill went first in 19 launches; the
  apply came on 0.4-0.8 ms later, and the arm timed as ovl768 did (+18.28
  against +18.45 ms/q). Going first gains nothing either way.
- Two knobs worth having, neither needed for the first measurement: a hold of
  about 1 ms after that release (worth about 1 ms/q in the probe; there it is
  a one-thread timed-wait kernel on the fill's stream, `k_probe_delay` in
  `work/coresid2-20261113/src/`), and the 48 x 512 shape with 33,280 B of
  dynamic shared memory a block.

*What to expect, NFS@Home I16* (the command in
`work/coresid2-20261113/run.py`: 60 q from 297000000, 127.6 ms/q installed,
quiet card). Three pairs a q at 2.6-3.0 ms each: −8 to −9 ms/q, 6-7%. The
probe could not see two things. The boundary ahead of the apply is no
longer side 1's 4608-block fill, so the kernel that held the card there in
two launches of three may be absent, or a different one may be present. And
the probe added a fill where the build moves one, so the rest of the chain
shifts.

The likeliest of those is the previous slab's trial division. In finding
158's base trace (`work/fillahead-slab/tdoverlap.py`, `tdoverlap.txt`; 40
slabs), its kernels run 1.0 ms inside each side-1 fill and 1.5-1.9 ms inside
each side-1 apply. The build takes that fill off the chain, and the host
queues the trial division as the pair starts (it waits on `eisect`, the event
ahead of the apply). So up to about 1 ms a slab of trial division lands
beside the pair, against 2.6-3.0 ms hidden. If the build measures under about
4%, look there and at the placement: `prepare_diag.py` there adds a block
sampler to the fill and to `k_apply`, and `placement.py` and `early.py` say
per launch whether the fill sat one slot an SM and whether the apply was at
full rate when it arrived.

Time it with and without `--no-fill-skip57` as well. The 5/7 skip is on by
default at several slabs per q because the fill is on the sieve chain there
(`pipe_fill_skip57`), and finding 148 measured it costing +0.8 to +1.0% on
C135 and C143, where a fill already runs beside the chain. The build takes
three of the four side-1 fills off the chain; side 0's stay on it, and the
option is one setting for both.

*Then the q boundary.* The next q's first side-1 fill beside this q's last
side-1 apply: the last quarter, another 2.6-3.0 ms/q (8-9% in all). It needs
the next q prepared a slab earlier and a third transform set a side, which
one-slab fill ahead already has.

*Gates.* Relations byte-identical, with finding 123's set: `abcheck.sh` with
and without the option, `growfail.sh`, tdskip (a slab skipped for bucket
overflow with an ahead fill already issued must drain as a
prepared-but-not-issued q does), `degradecheck.sh`, `skipcheck.sh`,
`fillcheck.sh`, `make check`, and kill -9 and clean-stop resumes with an
ahead fill in flight. Off, not refused, when the second array and the fourth
cursor buffer do not fit (+1.03 GB at I16).

*Other jobs, guesses only; everything above is one job on the 5070.*

- **C194 and SNFS-301 (I16, four slabs):** side 1's walk fill costs the same
  28-29 ms/q there as here (finding 148's overlap arms) on walls of 142 and
  148.5, so about the same milliseconds and 7-8% with the q boundary.
- **More slabs per q** (larger J, I17): more of the pairs are within a q,
  seven of eight at eight slabs, so the first build alone gets closer to the
  full figure.
- **One-slab plans (I15 and below)** already have fill ahead: c135 −6.3%,
  C143 −7.0%, c183 −1.3% (finding 123). Its ahead fill is the full grid at
  default priority, released without regard to the apply. At c135 and C143
  it won by filling idle gaps, the kernels are about a millisecond, and I
  expect little more. c183's −1.3% is the one to look at: its kernels are
  long enough to need the SM sharing that a full-grid fill cannot do. The
  launch rules above applied to the existing one-slab code are a change of
  launch parameters, and the cheapest experiment in this note.
- **Other cards:** not transferable without measuring. The 3060's best fill
  grid is four times the 5070's (finding 149).

**Provenance.** Items 1-4 and 6 came out of an outside review of this repo on
2026-09-03 and two rounds of correction. The review was right about the three
stale doc lines and about `PIPE_Q_SKIP`; it initially ranked resieve above
fill and proposed removing the enqueue barrier, and withdrew both. Its
`qsort` proposal and the first rebuttal of it were *both* wrong -- see
finding 92.

0. **The verdict band against the CPU — RUN 2026-08-20 to 09-02, findings 71,
   83 and 87.** Both sievers over the same q bands (same first q, width
   `10000 * ln q`, ~10,000 (q, rho) pairs each), c183 `I15e`, GGNFS at 16
   workers on this 9800X3D, neither running while the other was on the box,
   watts from the UPS with the monitors' 45 W subtracted:

   | | wall ms/pair, GPU / CPU | time | J per unique relation, GPU / CPU | energy |
   |---|---:|---:|---:|---:|
   | q = 130M | 103.13 / 298.98 | **2.90x** | 0.5649 / 1.5624 | **2.77x** |
   | q = 190M | 100.95 / 301.47 | **2.99x** | 0.5771 / 1.6958 | **2.94x** |
   | `2^15 x 2^14`, each siever's own best shape | | **3.09x** | | **2.89x** |
   | `2^16 x 2^14` | | **3.03x** | | **2.77x** |

   Yield agrees to 0.07-0.37%. **Quote ~3x time and ~2.8-2.9x energy**; the
   margin is rectangle-invariant and grows with q, because GGNFS's truncated
   factor base grows toward the full one (271.95 -> 298.98 -> 301.47 ms/pair at
   50M / 130M / 190M). These predate findings 100-154, which made the GPU side
   several times faster; the margin has not been re-measured. Rules that
   survive: **state the unit** (per (q, rho) pair or per prime q: the c183
   averages 1.528 roots per prime, and mixing them cost two corrections);
   **grade where the factor-base conventions agree** (above `alim`, or the
   q=50M band's 3.12x measures GGNFS's truncation, not the hardware); state the
   geometry in the log header and grade against the matching CPU row; dedup
   before quoting (raw is inflated 1.19-1.34x at band scale, 1.0002-1.0009 at
   probe width).
1. **Concurrent-q throughput — CLOSED.** Measured 2026-09-01 (finding 84): the
   knee is per kernel, and the gain saturates at two streams. Built as
   `--fill-concurrent` (finding 94, row 5) and two units in flight (findings
   108-109, rows 14 and 17). Left open: whether Ada shares the pre-Blackwell
   fill mechanism (the 3090 takes 13.5% off fill under concurrency where the
   5090 takes 23.7%).
2. **Startup fill autotune — BUILT AND DELETED 2026-09-01 (finding 85).** The
   ladder timed repeated fills of one lattice, warm and steady-state, and picked
   the worst of three grids against a real band. `tune.sh` (finding 146) is the
   offline replacement, and the per-card answers are row 44. If an in-band
   tuner is ever built, finding 85 sets its shape: run the candidates
   interleaved on the **same** first q of the band (15 of 16 interleaved reps
   picked the in-band winner; 10 q rank but do not size the effect), suppress
   or deduplicate the tune passes' relations, check whether L2 warmth from the
   previous candidate's fill of the same lattice biases it, and re-derive both
   guards (a >3% margin refuses the real 2-3% wins; a >10% spread guard never
   fires at two reps). `nregion` cannot be tuned this way: it sizes the bucket
   array, `k_apply`'s shared memory and the slab plan before allocation, and
   trades fill against apply, so it needs finding 81's traffic model. The ladder
   code exists in no ref.
3. **Full vs q-truncated factor base — CLOSED 2026-08-18, do not build it
   (finding 67).** Worth 10-15%, not the ~25% an entry count suggests:
   cutting the base 53% cuts the bucket records only 8%, since they go as
   `Σ1/p` (finding 59). Left: the duplicate tool matches msieve's duplicate
   count on the c151 exactly but not its denominator (67,165,877 against the
   67,043,952 on disk), so do not quote it as reproducing msieve until that is
   reconciled.
4. <a id="low-cpu-plan"></a> **Low CPU use and tolerance of competing work —
   reopened 2026-10-12 for NFS@Home.**

   **Deployment objective:** retain GPU cofactorisation and keep sustained
   aggregate process CPU use below one logical CPU, preferably with headroom.
   Measure CPU seconds and the throughput of other host tasks as well as
   sieve relations/s. A small isolated sieve slowdown can be acceptable if
   total useful work on a volunteer host improves. No fractional-core target
   has yet been demonstrated. [Finding 106](RESULTS.md#finding-106--a-plan-for-lower-cpu-use-event-waits-fewer-handoffs-then-queued-gpu-work) records
   the code inspection, sources and proposed experiments.

   **WSL2 caveat, 2026-10-13 (finding 107).** CADO enables
   `cudaDeviceScheduleBlockingSync` by default, yet its GPU-feeding threads
   use 80-90% of a core each on this box, mostly as system time, while
   waiting in `cudaStreamSynchronize`. Before the step below, check with a
   small wait microbenchmark, or `--blocking-sync` CPU-seconds, that a
   blocking wait actually sleeps under WSL2, and repeat on native Linux.
   **Native Linux done, 2026-11-04 ([finding 151](RESULTS.md#finding-151--on-native-linux-a-blocking-wait-sleeps-0003-of-a-core-over-10-ms-waits-at-23-µs-more-per-wake-plain-events-spin-at-a-full-core-under-every-schedule-flag---blocking-syncs-included-as-finding-106-said---blocking-sync-already-takes-c143-from-100-to-069-of-a-core-on-the-3060)):**
   it sleeps, and plain events spin under every flag. WSL2 and native Windows
   are not run (`work/waitbench/`). **Parked 2026-11-04, Kyle's call:**
   freeing part of a core is not worth wall time.

   **2026-11-09, for wall time under load rather than CPU (finding 152):**
   two count reads per q set the size of trial division's launches, after
   the intersect and after the rank scan. They are the remaining points
   where the GPU waits on the host. Traced so far on the 5070, with a quiet
   host and before finding 150, the card's total idle time is 2.8-5.0% of
   wall on small jobs (C143 and c135, findings 134, 135 and 147), 1.4% at
   C148 and 0.5% at I16. TD's survivor-count round trip is 0.4-0.6% at c135.
   C183 and C194 are not traced. If an `nsys` trace of C143 on HEAD shows
   they cost wall on an idle card, first size those launches on the device, as
   `--td-ahead` does for the record pass. Then try a third q in flight where
   VRAM allows, which means the small jobs. More depth without removing the
   count reads only buys slack. A general scheduler for N q in flight is the
   cleaner design, but it would rewrite `run_pipeline_impl`'s staging
   drains, speculative issue and checkpoint replay; not worth it for this.

   **First: complete and measure the blocking-wait option.** The device
   scheduling flag set by `--blocking-sync` does not cover
   `cudaEventSynchronize` on events made with plain `cudaEventCreate`.
   That is how the side, TD and intersection events are currently created.
   NVIDIA documents that they busy-wait unless the event itself has
   `cudaEventBlockingSync`. Make this an opt-in experiment, preserving
   timing where required. The earlier +2.4% wall-time result for the existing
   flag (finding 56) is not a measurement of fully blocking event waits or
   of the CPU capacity they could release.

   Then, guided by a CPU/API trace:

   1. **Reduce GPU-to-host-to-GPU handoffs.** Keep survivor/accepted counts
      on-device where subsequent kernels can consume them. Use bounded
      allocations and checked overflow/retry, batch status readback at a
      completion boundary, and retain all correctness/error gates. Merely
      making a count copy asynchronous does not help if the next launch
      still needs the count on the host.
   2. **Graph repeated stage sequences.** Cofactor rounds are a candidate
      because selection counts already stay on-device; TD needs the
      readback work above. Explicitly handle changing parameters, capacity
      growth and cofactor chunk adaptation. Graph capture of the existing
      synchronizing path is not a drop-in operation. Keep watchdog-sized
      kernels. This renews investigation of historical item 4.2 for CPU use,
      without reviving its withdrawn 1.56 ms/q speedup estimate.
   3. **Queue ahead with one submitting thread.** Two q in flight with one
      host thread is now built and the default (findings 108-109,
      NOW/NEXT rows 14 and 17): 8-20% faster on one-slab plans, 2.6-4.2% on
      slabbed ones, still one host thread
      at ~1.0 CPU, so the CPU objective still rests on the steps around it.
      Deeper queues: start with two or three work descriptors and pinned
      staging buffers, retaining each buffer
      until its GPU consumer has completed. Prepare successors or format
      earlier output while the GPU runs; block only when space/results are
      needed. Ordered work may reuse the bucket allocation; concurrently
      executing whole q requires independent mutable state and a VRAM
      budget. Bound stop latency, and checkpoint only durably completed work.
      Queue depth and useful stream overlap must come from measurements.
   4. **Make host preparation/output cheaper.** Reuse sort scratch instead
      of per-q allocations, investigate sharing the small-prime transforms
      for sieve and TD, and batch formatting/readback. Keep one host worker
      initially. Work already overlapped with GPU execution still consumes
      CPU, so hiding it does not satisfy the CPU-use objective on its own.
      *(Host preparation portion done & installed 2026-12-03 in NOW/NEXT row 66 /
      finding 181 (`3f4892a3`): 3.0×–3.4× lower per-q host prep across I13–I16.)*

   **What the earlier measurements still establish:**

   - Preparation-only overlap (historical item 4.1) has limited measured
     headroom. Finding 89 already hides side-0 and TD preparation under
     transforms. Finding 91 leaves roughly **0.5 ms/q**, about 0.5% on its
     C183 case, exposed in side-1 preparation. Adding preparation threads
     alone has no demonstrated large benefit.
   - Nice, whole-process affinity and real-time priority did not improve
     the measured throughput in finding 56. They are not the proposed
     mechanism. Avoid CPU oversubscription; a logical CPU left idle is not
     a reserved physical core, and WSL adds the host scheduler.
   - Finding 96 is the current C183 contention measurement: about 3% rate
     loss near one runnable thread per logical CPU and 6% at roughly 1.7x.
     Finding 53's much larger penalty remains unexplained and is not a
     universal bound. Small jobs have more frequent host handoffs.
   - **Finding 152 (2026-11-06, i5-2500K, 4 cores, no SMT):** there the
     cost is time-slicing. Competing work at nice 0, twice the cores, costs
     C143 37%, C147 22% and C183 6.7%; at nice 19 it costs 1.6%, 0.8% and
     0%. `--blocking-sync` does not help. Nice works on that box, unlike
     finding 56's, because nothing time-slices below one thread per logical
     CPU on the 9800X3D.

   **Acceptance:** interleave baseline/variant runs on C143 and C183/C194,
   idle and with realistic competing CPU work. Record process user+system
   CPU seconds/wall across all threads, CPU seconds per million relations,
   relation rate, competing-task throughput, GPU gaps and wakeup delays.
   Check relation identity for scheduling-only changes, buffer limits,
   memory use, stop responsiveness and checkpoint/resume. Validate relevant
   Linux and Windows/WSL paths. Investigate finding 105's conflicting elapsed
   clocks before precise cross-timer attribution. All changes above are
   **proposed and unmeasured**, not shipped.

5. **True rectangle maximum** for the norm approximation — one safe band-wide
   scale, or a few scale/slice-table buckets, gated at low/mid/high q on more
   than one job. **Low value at the geometry we deploy, and blocking nothing.**
   The 1:1 anomaly that drove it was a geometry mismatch (finding 65:
   `gnfs-lasieve4I15e -J 15` covers our `2^16 x 2^14`); at matched rectangles
   our yield is 0.979-0.981 of GGNFS's, flat in aspect ratio, area and j, which
   is the shape of a constant downstream residual (finding 62), not of a norm
   approximation degrading with the rectangle. `sieve_allowance` and
   `sieve_bound_checked` are exonerated by arithmetic. The payoff is job-shaped:
   where the special-q side is degree 1 (snfs236) largest-term and
   true-rectangle are the same number. What came out of it is the rule in
   "Measured": buy area with I, not J.
6. **Whole-box power — the meter exists** (the UPS reports real watts; read W,
   not VA, which is ~4% high; subtract the monitors' ~45 W). The host constant
   is **~105 W** (idle box including the GPU, ±7%, average it), and the GPU
   idles at **30 W** on this box, not the ~16 W P8 figure first assumed. At the
   verdict band (item 0, undervolted card): GPU sieving **240 W**, CPU sieving
   at 16 workers **~236 W** (finding 71). The board sensor is trustworthy: the
   card's swing at the wall sits a few percent above its swing on the board
   sensor, as PSU losses predict. Two traps: elastic background load (ECM
   expanded into the sieve's freed core and drew more), so pin or stop it; and
   power falls as a workload gets more memory-bound, so an ALU-bound stand-in
   overstates a siever's draw (ECM drew 33% more per core than GGNFS).
   Ambient matters too: the same voltage curve drew 133.5 W board in August
   and 147-153 W in September heat, so quote board draw beside any rel/J.
7. **Our survivor gate against GGNFS's — CLOSED 2026-08-17 (finding 62).** At
   each siever's own gate our cofactor volume matches GGNFS's within 0.4%
   (c183 I14e) and 0.03% (C194 15e). Do not "fix" the matched-lambda asymmetry
   by tightening the default: the gate finds every relation GGNFS finds.
8. **A = 32 sieve areas and MFB widening — CLOSED 2026-09-01 (finding 82).**
   `lpb` to 64, `mfb` to 127 per side, and `A = 32` slabbed: AS276 at
   `--logI 17 --J 32768 --maxbits 17` plans 8 slabs of 4096 rows unaided, every
   norm rebuilds, and the recovered rectangle is GGNFS's own `2^17 x 2^15`;
   setup allocation 2.71 GB, so a 12 GB card runs it. Left: a like-for-like
   timing against NFS@Home at that geometry on an idle card.
9. **Dead factor-base parses under `--sq-side 0` -- CLOSED 2026-09-02,
   finding 86: both defects are stale, and startup on the client's job class
   is 1.9 s** (0.2% of a 900 s unit). Left, neither worth scheduling: runs
   without `--fb1` (GPU factor-base generation) were not timed, and c194's
   ~3.45 s is a bound rather than a measurement.
10. **GPU power-limit sweep — MEASURED 2026-08-17 (finding 61); a floor, not
    a knee.** The sieve is not power-limited at stock. At the 175 W floor:
    +5.0% whole-box rel/J (the board sensor overstates it 1.8x). The undervolt
    (~2900 MHz at 950 mV) gave +14.6% whole-box rel/J for +6.7% time and was
    removed 2026-09-11 ("Measured": power and the undervolt). Left: where the
    knee is (900 mV untried).
11. **Apply breakdown — CLOSED (findings 60, 75).** Apply is issue-limited with
    a balanced mix, and the cheap win was occupancy: `__launch_bounds__(512, 3)`
    gave apply −12.6%, wall −4.6%. **Check `Block Limit Registers` against
    `Block Limit Shared Mem` before concluding a kernel is out of cheap
    headroom.** `NORM_FAST_LOG2` and `NORM_CANCEL_TOL` are build switches for
    re-pricing the norm's accurate `log2f` and cancellation guard on another
    job.
12. **Unattended operation — checkpoint, resume, clean stop, logging**
    *(added 2026-08-07, owner-stated requirement; scoped 2026-08-11)*. The GPU
    should not idle waiting on a human any more than it should idle waiting on
    the host thread; item 4 is the within-job half of this and this is the
    between-job half. Split into three pieces, in dependency order.

    **12a. Checkpoint / resume / clean stop — BUILT 2026-08-11, VERIFIED ON A
    GPU 2026-08-16**, in `bench/ckpt.h` plus changes to `pipeline.cuh`,
    `bench_main.cu` and `cofac.cuh`.

    **The result is stronger than "no relations lost": a stopped and resumed
    band reproduces the uninterrupted one byte for byte.** A 1500-q c147 band
    (`--cofactor`, 178,406 relations, 23.2 MB) was run three ways — straight
    through; `SIGINT` at q 776 and resumed; `kill -9` at q 671, a 25-byte torn
    line appended by hand to the `.part`, and resumed — and all three files
    have the same MD5. The torn tail was truncated away, and all 178,406
    relations pass `--check-relations`. The same comparison without
    `--cofactor` (where the `--candidates` batch is non-empty) gives
    byte-identical relation *and* candidate files, with no NUL run from a
    mis-sized `ftruncate`.

    Each constraint in the checklist below was exercised as a case rather than
    read: the clean stop drained 125k queued candidates and exited 0 in 0.2 s;
    `--stop-file` stopped at q 896 with a valid resume point, and a stop file
    that already exists refuses to start; the lock named the live pid and
    refused a second writer, released itself on a clean exit, and was taken
    over when the recorded pid was gone; a resume with `--lpb 29` was refused
    on the fingerprint; the single-q path refused to continue a resumable band;
    `--restart` discarded 3.5 MB; `--nq 1500` became 724 remaining after 776
    completed, so the two sessions summed to exactly the band that was asked
    for; and resuming a checkpoint holding 9.6 MB of candidates without
    `--candidates` was refused rather than stranding them. `make check` passes
    (cofcheck's 30 cases, fbgencheck, sqgencheck, fbtest).

    Unverified still: **anything on a multi-day timescale** — every case above
    is seconds to a minute long — and resume across a *reboot* or a different
    machine, where the page cache is cold and the fsync ordering is what is
    actually being tested.

    **One unexplained observation, recorded so it is findable if it recurs.**
    The first interrupt attempt of the session (2026-08-16 22:20, `timeout -s
    INT 15s`, another GPU job having just exited) died with no clean-stop
    output at all: empty `.part`, no sidecar, and the lock left behind. Six
    later interrupts — three direct `kill -INT`, `timeout -s INT`, `timeout
    --foreground -s INT`, and `--stop-file` — all drained and checkpointed
    correctly, so it did not reproduce and the verification above stands. The
    signature to watch for is a band that exits on a signal with no "stopping
    cleanly" line: that means the handler did not run, and the run loses
    everything since the last flush rather than nothing.

    The mechanism rests on one property of the existing code:
    `pipeline.cuh:1228` flushes the cofactor queue *before* enqueuing the
    current q rather than splitting it, so `cofq_flush` never straddles a
    special-q. At every flush the `.part` file therefore holds exactly the
    complete relation set for every q processed so far and nothing partial — a
    checkpoint the run already produced and simply did not record.

    So: after each flush, `fflush` + `fsync` the `.part`, then write a sidecar
    `NAME.part.ckpt` recording the next `(q, rho)`, the byte offset, the
    relation count, and a job fingerprint. Resume truncates the `.part` to that
    offset (which also removes any torn final line) and restarts at that
    `(q, rho)`. Exact, and independent of the factor-base convention.
    `--restart` discards; `--stop-file PATH` stops cleanly for unattended runs;
    a `NAME.lock` refuses a second writer and clears itself if the recorded pid
    is gone.

    **Rejected: inferring the resume point from the primes in the relation
    lines.** It is the obvious approach and it is ambiguous under the
    convention the pipeline actually runs. The full factor base is in force —
    item 3's per-q truncation is not built, all three kernels still take the
    full `fb->n` — so a relation is re-found at *every* band q dividing its
    sq-side norm: measured P(re-found) 70.2%/72.3%, mean 1.82 sq-side primes
    per relation. A line typically carries ~2 in-band primes and nothing
    distinguishes the one that produced it. The failure is asymmetric —
    guessing high skips q and loses relations silently, guessing low only
    re-sieves an overlap that msieve deduplicates — so a guess is survivable
    but not auditable. Note it becomes exact *under* truncation, where the
    producing q is the largest sq-side FB prime; that it depends on an open
    experiment (item 3) is itself the reason not to build resume on it. Keep
    prime-scanning as a separate human-read diagnostic for files with no
    sidecar, reporting a conservative (minimum) resume point.

    Constraints the implementation had to meet, each of which is a way to lose
    or corrupt relations. They are listed because they are the review checklist
    for anything that touches this code again, not because any is outstanding:

    - **The `.part` used to be destroyed.** `pipeline.cuh:1588` removed it on
      any failure and `:1030` opens it `"w"`, which would truncate the file
      being resumed from. The reframe is that `.part` is the durable artifact
      and the rename to the final name is only the "band completed" marker.
      It is now kept on failure **iff a sidecar was actually written** — not
      merely because a relation file was opened. Under `--cofactor` the file is
      empty until the first flush and that flush is what writes the first
      checkpoint, so an unresumable `.part` holds nothing; keeping one would
      strand every rerun on the startup refusal, which is the one wedge an
      unattended queue cannot recover from.
    - **A failed checkpoint write must not fail the band.** A missed checkpoint
      costs at most one flush of re-sieving; aborting costs everything since
      the last good one. It warns once and continues.
    - **Never checkpoint between flushes under `--cofactor`.** At the top of an
      arbitrary q the queue holds up to a flush of candidates that are not in
      the file; recording that position as the resume point drops them.
    - **A clean stop must drain.** SIGINT/SIGTERM sets a flag, checked at the
      top of the q loop after the next `(q, rho)` is pulled: flush the queue,
      fsync, checkpoint that pair, exit 0. A planned stop then loses nothing,
      against up to one flush of re-sieving after a crash (~67 q on the c183,
      but **686 q on the SNFS job**, which enqueues 191 records/q instead of
      1,956 — `pipeline.cuh:1385`). Second signal exits immediately; the
      previous checkpoint stays valid.
    - **The derived scale and allowance must be carried in the checkpoint.**
      They are derived once from the *first* q of the band
      (`bench_main.cu:1312`, `q0 = ql[0].q`) and held band-wide — that is the
      fixed-scale approximation under "Known defects". Re-deriving them from
      the resume q would silently change the survivor gate partway through a
      run, which is exactly the kind of inconsistency an item-0 verdict cannot
      absorb. Measured on the c147: the carried gate is scale 0.900/1.100,
      bound 56/65, against a fresh derivation at the resume q of 1.250/2.925,
      bound 76/169. Not a rounding difference — a different sieve.
    - **A relation that verifies proves the polynomial, not the parameters.**
      `--check-relations` (`bench_main.cu:732`) is host-only and cheap, so
      spot-checking a few lines of the `.part` is worth doing — but logI, J,
      lambda, mfb, lpb, sq-side and the FB convention can all differ while
      every line still reconstructs. Hence the fingerprint; refuse a mismatch
      rather than appending incoherent yield to a valid-looking file. The
      fingerprint therefore covers the polynomial, lim/lpb/mfb on both sides,
      logI/J, sq-side, **`--maxbits`** and **the whole cofactor configuration**
      — dropping `--cofactor` on a resume switches the file from queue-emitted
      to trial-division-only *and* the checkpoint discipline from
      flush-anchored to a timer, and the ECM/rho bounds decide which cofactors
      split at all.
    - **Sample only the checkpointed prefix.** A torn final line past the
      offset is the normal shape of a `kill -9` and is about to be truncated
      away; scanning to EOF would refuse a sound file.
    - **Take the lock before anything destructive.** `--restart` unlinks the
      `.part`, so acquiring the lock after that (or after the factor-base
      parse) lets it delete a running siever's output and report the conflict
      afterwards, with the victim still writing to an unlinked inode and its
      final rename doomed to ENOENT.
    - **Resume needs the original band.** The single-q fallback builds `ql[0]`
      from `--q`/`--rho` and never consults the checkpoint, so resuming into it
      would truncate the `.part`, sieve one unrelated q, call the band complete,
      rename over the final name and delete the sidecar. The band source is not
      in the fingerprint, so this is checked separately.
    - **`--target-rels` counts what is already on disk**, or a resumed run
      overshoots by the whole prior amount.
    - **`--candidates` has its own `.part`** and must be truncated to a
      consistent point in the same checkpoint — with the same length guard the
      relation file gets. Unguarded, a short file is *extended* by `ftruncate`
      and the gap is a run of NULs no parser survives; and because
      `--candidates` is not in the fingerprint, a resume that omitted it would
      record `cand_bytes = 0` and the next resume that supplied it again would
      truncate the whole file away.
    - **A lockfile**, because two processes appending to one `.part` is silent
      corruption and a job queue makes that a realistic accident. It must clear
      itself when the recorded pid is gone: `SIGKILL`, OOM, power loss and the
      second-signal `_exit` all skip the unlink, and a lock needing a human
      defeats unattended operation more thoroughly than the race it prevents.
    - **`--nq` is a per-session budget** once a run can resume. It is reduced by
      the completed count, so the messages that echo it must add that count back
      or they print a number nobody typed. The wind-forward to the exact `(q,
      rho)` also must not be charged against the generator's own limit, or the
      band stops early and reports a range exhausted that is nowhere near it.

    **12b. Logging — BUILT 2026-08-16**, in `bench/runlog.{c,h}` plus the
    reporter and warning sites in `pipeline.cuh` and the header block in
    `bench_main.cu`. `--log PATH` appends a run log; `--log-every S` sets the
    record period (default 300 s, ~864 lines over three days, so **no
    rotation**). Both are `--pipeline`-only and resolved through
    `boinc_resolve_filename_s()` like every other named output.

    A tee was the obvious version and worth less than it looks: finding 53 is
    that host contention costs up to 29% of wall while every GPU counter reads
    normal, and that any cross-box wall or ETA comparison is invalid without
    knowing host load on both. So each record carries `GPU-accounted / wall`
    (the running form of the band summary's line, built from the same terms),
    GPU utilisation, board watts and the host load average alongside q,
    relations, candidates, ms/q, percent and ETA. The header block carries the
    commit (`git describe --dirty`, stamped into `runlog.o` alone so a commit
    costs no CUDA recompile), the full argv, the job fingerprint, the card with
    its PCI ID and driver, the **geometry labelled `I14e`/`I15e`**, the
    **factor-base convention** with entry counts and whether the base is
    truncated, the derived gate, and the resume point. Finding 55 is what that
    header exists to prevent.

    Verified on a GPU 2026-08-16, c147: header, heartbeat, band-end record,
    the `isatty(1)` split (a redirected console gets whole lines every five
    minutes — its own constant, *not* `--log-every` — instead of a `\r` line
    and a stray `\033[K`), and NVML binding. The `resume` note was exercised by
    12a's verification the same day — a resumed session appends its own header
    block, carrying the resume point and the narrowed band. **Not yet
    exercised: a BOINC-resolved log path.**

    Three implementation notes worth keeping:

    - **`nq` and `rel` mean the same thing in every record**, including the
      band-end one: totals across sessions, with `rel` counted the way the
      heartbeat counts it (what reached the file, not the subset trial
      division finished — 374 against 111 on one smoke run). Session-only
      aggregates carry their own `_session` keys. A log where one key means two
      things is worse than one field short, because nothing in the file says
      which reading applies to which line.

    - **NVML is bound by PCI bus ID, never by CUDA ordinal.** NVML enumerates
      by PCI order while CUDA can be reordered by `CUDA_DEVICE_ORDER` and
      renumbered by `CUDA_VISIBLE_DEVICES`, so an ordinal reads another card's
      watts whenever those disagree — silently, and precisely on the multi-GPU
      hosts of item 13. It is `dlopen`ed, so there is no build dependency and a
      host without the driver library logs `n/a`.
    - **Every record carries monotonic elapsed seconds as well as a
      timestamp.** Observed on this box during the verification run: WSL2
      resyncs its clock to the Windows host, and one band's records came out
      with a two-second backwards step mid-run, which is enough to make a
      record appear to precede the one above it. Compute rates from the
      elapsed column; the timestamp is for lining a run up against a meter or
      another machine.

    **12c. The queue itself.** A job list consumed without intervention, so
    finishing one job starts the next rather than leaving the card idle
    overnight. Depends on 12a; unscoped beyond that. **Item 9 stops being
    cosmetic here**: its ~15–20 s of redundant startup is noise in a multi-day
    run and real overhead in anything that restarts the process per job.

    **12d. Stall detection — BUILT 2026-09-05**, in `bench/watchdog.{c,h}`
    plus heartbeat calls in `pipeline.cuh` and `cofac.cuh`. *(Prompted by
    intermittent freezes on this box over the preceding few days: the process
    stays alive and responsive to signals, and simply stops making progress.
    Seen both under `ggnfs-distributed` and running `bench` directly, with no
    identified trigger.)*

    **The problem it solves is that a stall silences every instrument at
    once.** The `\r` progress line, the run-log record and the per-q timers are
    all written by the loop that stopped, so after the fact there is no way to
    tell the two possible bugs apart. A watchdog thread — the one thing not in
    the stall — watches a heartbeat the sieve thread bumps (a pointer store
    and a counter, no lock, nothing that can itself block) and reports the
    phase, the `(q, rho)`, the slab, and **NVML utilisation and board watts**.
    That last pair is the whole point: **near 100% means a kernel is not
    terminating** and the phase names it; **near 0% means the host side is
    stuck**. From the second report — and only once the kill is armed, i.e.
    inside the band — it also signals the sieve thread once for a backtrace:
    frames in `libcuda` say device-side, ours say ours.

    **OFF BY DEFAULT, decided 2026-09-06.** The give-up threshold is a claim
    about how long a phase can legitimately take, measured on one card, one job
    and one geometry; on a slower host or a much larger per-q workload it would
    kill a run that was merely slow, on a machine whose owner never asked for
    it. Disarmed it is two predictable branches per slab and no thread, so
    nothing in the band pays for its existence. `--watchdog S` turns it on for
    a host suspected of freezing.

    **`--watchdog-kill` (default 600 s, once armed) then makes a freeze fail
    instead of hang.** A frozen process holds the card, the work-unit lease and the
    output file for as long as nobody is watching, which is worse than any
    exit; hardware that has begun to fail does not always return an error
    `CUDA_CHECKED` can see. It exits `BENCH_EXIT_STALLED` (4), distinct from 1
    and 3 so a client reads it as "this host wedged, reissue elsewhere". The
    exit is a bare `_exit` from the watchdog thread — it writes no output
    file, so the last checkpoint is intact and 12a's resume replays from the
    last whole special-q, losing at most the q in flight.

    Two design points that are easy to get wrong:

    - **The kill is armed only on entering the band loop.** Factor-base
      generation and a multi-gigabyte `--check-relations` resume scan are
      legitimately slow under one coarse phase label, and killing a healthy
      run there would be the watchdog causing the failure it exists to report.
      Startup still *reports*. The three resume-scan loops in `cofac.cuh` carry
      heartbeats so a long `.part` gate does not read as a stall.
    - **Report and kill thresholds are an order of magnitude apart** because
      they answer different questions. A false report costs eight lines of
      stderr; a false kill costs a special-q. Verified 2026-09-05: a two-q
      AS276 band at a deliberately absurd `--watchdog 3` reported only the ~5 s
      factor-base load and nothing inside the band, and a harness driving the
      real `watchdog.o` produced report → report-with-backtrace → exit 4 on
      schedule.

    **HARDENED after review, 2026-09-06.** Five fixes worth keeping as design
    constraints rather than diff noise, because each is a way the watchdog
    could have become the failure it exists to report:

    - **Nothing on the report or kill path may touch stdio.** `fputs(stderr)`
      takes the FILE lock, and "blocked in printf on a pipe nobody drains" is
      an ordinary way to be host-stuck — the sieve thread would hold the lock
      the watchdog needs, and the kill would never fire. Raw `write(2)` and
      `open`/`write`/`close` throughout.
    - **The kill is tested before the report and before NVML**, so no query and
      no write can sit between a wedged run and the exit that frees the card.
      It also makes a `--watchdog-kill` below `--watchdog` behave as asked
      instead of being silently clamped up to the report threshold.
    - **NVML at most once per stall, and never before the phase/q/slab have
      been written.** Those calls are ioctls into the very driver a stall may
      have wedged. They kept answering throughout the 2026-09-06 incident,
      which is why they are still here at all.
    - **The backtrace is gated on the kill being armed.** `backtrace()` is not
      async-signal-safe — its first call goes through the loader and malloc —
      so firing it during a merely-slow startup, while the sieve thread holds
      either lock, would deadlock the run. `SA_RESTART` too: an interrupted
      `fsync` or driver ioctl must not be the price of a diagnostic.
    - **`runlog_gpu_bind` is called exactly once, before the thread exists.**
      A second bind on the `--log` path raced the running watchdog over
      `L.dev`/`L.nvml_util`, which the failure path NULLs and `dlclose`s.

    **WHAT IT FOUND, 2026-09-06 — the freezes are the CARD, and this box's
    freezes are not a `cuda-sieve` bug.** A GMP-ECM GPU run (a wholly unrelated
    codebase) hung with the identical signature: last progress at 24.8% with a
    steady ETA, then nothing. Live state showed the GPU at 0-1% util clocking
    *down* (P1 to P5, 38 W to 19 W) while the main thread burned 100% user CPU
    with **system time completely flat** — a userspace spin making no syscalls,
    i.e. the CUDA runtime busy-waiting on a completion that never arrived.
    Linux `dmesg` was clean, because under WSL2 the driver is on the Windows
    side: `nvlddmkm` Event 153, "Error occurred on GPUID: 100", **11 times in
    14 days and accelerating** (2 on 8/24, then near-daily, 5 on 9/6), one of
    them 7 minutes after that last ECM progress line.

    So the fault is real and in the card or its driver; WSL2's contribution is
    only that it turns a driver error into a silent hang rather than a
    `CUDA_ERROR` the caller could see. Two consequences worth keeping: **a
    freeze here is not evidence of a bug in this program**, and the same fault
    **cannot explain a wrong relation** — it wedges rather than corrupts, which
    is consistent with a long history of msieve never rejecting a relation from
    this card.

    **12e. The OTHER watchdog -- the DEVICE's, not ours -- MERGED 2026-09-11,
    MEASURED 2026-09-12 (RESULTS finding 95).** 12d is a host thread watching
    for a stall. This is the opposite direction: the HOST OS killing a kernel
    that runs too long. Windows' display watchdog (TDR) terminates a kernel at
    ~2 s by default, surfacing as `cudaErrorLaunchTimeout`; AMD's reports the
    vaguer "unspecified launch failure". Both were seen in the field on slower
    volunteer hardware. A cofactor round's duration is set by its parameters
    (rho runs `budget << r` iterations, ECM runs `curves` curves, both over
    every selected record), so a slow enough device crosses the limit on a
    launch a fast one completes comfortably.

    `--cof-chunk` (Greg, in `cofac.cuh`) slices a round across several launches
    on the RECORD axis, which is the only axis that cannot change a result --
    each record's `mz_split` is independent and untouched. 0 = AUTO, sized from
    the device: the slice floor is `blocks * threads`, one record per thread.

    Verified on the 5070 2026-09-12: relation files are BYTE-IDENTICAL across
    `--cof-chunk` 131072 / 0 / 4096 (one md5, 769,448 bytes, 5245 relations
    over a 300-q band), and `cofcheck.sh` passes 51 of 51. Auto costs **+1.86%
    of the cofactor stage and +0.72% of wall** on this card, where the floor
    (73,728) sits below the flush (130,031) so auto parks at two launches per
    round for the whole band. **An earlier reading of this projected ~20% by
    carrying across the RTX 3090 numbers in `cofac.cuh`; that was wrong by an
    order of magnitude. The 3090's floor is 125,952, and its table's +21.7%
    datapoint is at chunk 65,536 -- BELOW that floor, the regime the floor
    exists to prevent and which auto cannot select. Its 131,072 datapoint is
    at or above the floor and costs +0.5%, which is the one that actually
    establishes the floor works.** Finding 95 has the full partition.
    Recommendation: leave it on auto.

    **What chunking CANNOT bound, in two forms -- the floor is one record, and
    one record's work is whatever its parameters say.** `cofac.cuh` documents
    the ECM form: a large enough `--ecm-b2` makes a single record's stage 2
    exceed a watchdog no matter how the list is sliced. `cofq_init` warns above
    20,000 giant steps/curve; the derived default is ~194-500, and the
    configuration known to kill gfx1103 is `--ecm-b1 400000` (~320,000 steps).

    The RHO form is not documented there and is worth stating (found in review
    2026-09-12). Slices are cut against the batch `n`, but each round compacts
    the survivors into the low indices, so once the live count falls below the
    slice the whole round lands in `[0, step)` and the remaining slices launch
    empty -- `k_cofac`'s own comment concedes this ("what the later rounds
    mostly do"). Those late rounds carry `budget << r`, the LONGEST per-thread
    work in the flush, and they are the ones that end up unsplit. Slicing
    harder cannot help: below one record per thread the launch duration stops
    falling and only idle threads are added.

    This is a real limit on the protection, not a defect in it. At the
    pipeline default of 4 rounds it still cuts the peak launch roughly in half
    on a small device (round 0 unchunked is ~15 records x `budget`; chunked,
    1 x `budget`; round 3 is 1 x `budget << 3`, which is below the unchunked
    round 0). It would stop helping at 6 rounds -- the `--cofac` default,
    which does not auto-chunk anyway. **So `--cof-chunk` bounds the FIRST
    rounds well and the last rounds not at all**, and a device that still trips
    its watchdog should be given fewer rounds or a smaller budget, not a
    smaller chunk.

13. **Validate the BOINC GPU assignment — CLOSED 2026-08-17.** Greg Childers,
    who reported the original failure (every task on a multi-GPU host landing
    on device 0), reviewed and signed off on the assignment change, and a BOINC
    queue runs with it. To re-check the read path after a change to it (a
    silent regression looks exactly like success on a single-card box): a
    `HAVE_BOINC=1` build run in a directory holding a hand-written
    `init_data.xml` exercises the whole path. Pin (a) an NVIDIA assignment read
    and used; (b) an assignment overriding a conflicting `--device`, with the
    notice printed; (c) a non-NVIDIA `gpu_type` refused; (d) no assignment
    falling through to `--device` and then CUDA's default; and an assignment of
    1 on a one-card box giving the bounded "sees only 1 device" refusal.
14. **Use the survivor cell's real resolution — MEASURED AND CLOSED 2026-08-18
    (finding 66): no win, do not build it.** Dropping the 10-13% of survivors
    admitted on `las_scale`'s 8-bit rounding changed nothing (112.44 against
    112.43 ms/q): the survivor list is nearly free downstream, so **survivor
    counts are a poor proxy for work** in any cross-siever comparison.
15. **Older cards.** Both the pipeline and the standalone apply benchmark read
    `cudaDevAttrMaxSharedMemoryPerBlockOptin` from the selected device at run
    time (2026-08-21); `--region 14` stays the default. **Qualified on sm_61
    and sm_75, 2026-09-09:** a GTX 1080 and an RTX 2080 Ti (k8s pods, CUDA
    12.8.93, `GPU_ARCH=61` / `75`) passed `--verify-only`, reproduced
    `oracle/c183.fb1` with `fbgen_gpu` byte for byte, passed `cofcheck.sh`, and
    gave a c183 `--pipeline --cofactor` band the same counts as the 3090/4090.
    `GPU_ARCH_all` is sm_75/80/86/89/90/120 (`Makefile` and
    `build_windows.bat`); `GPU_ARCH=full` adds sm_50/52/60/61/70 and needs CUDA
    <= 12.8 (CUDA 13 rejects sm_61; both build paths refuse a >= 13 nvcc for it
    with an explicit error). Only sm_61 and sm_75 are hardware-confirmed.

    On Turing, `__launch_bounds__(512, 3)` asks for more threads than an SM
    holds (1024), so ptxas ignores the min-blocks hint with twelve warnings,
    nine of them `k_apply`'s. Making the bound depend on `__CUDA_ARCH__` is
    cosmetic: shared memory binds first (`k_apply` at region 14 needs ~33 KB
    against Turing's 64 KB, so one block per SM, 50% occupancy; region 13 gives
    two). **The only real lever on Turing is `--region`, and it is unmeasured**;
    a rental for it is Turing only (20x0 / 2080 Ti / T4). Deferred from the
    2026-09-12 review: `bench.h`'s `TD_RECORD_THREADS` comment omits sm_75, and
    the version gate checks only that nvcc is not too new, not that it is new
    enough for sm_90/sm_120.
16. **Build wall time — MEASURED 2026-08-20: the cause is `CF_LMAX=4`.** The
    fourth limb took sm_120's ptxas from 277 s to 754 s; dropping targets buys
    nothing, since `-t 0` builds them concurrently. Not re-measured since the
    PTX arithmetic (findings 125, 153) or the degree copies (finding 144, sm_120
    kernel compile +17%). **A zero exit from `make` is not evidence a build
    happened** (finding 75): check the binary's mtime before benchmarking
    against it. For iteration, `make GPU_ARCH=120 CF_LMAX=3` is a shippable
    binary; cofcheck pins 3- and 4-limb output byte-identical.
17. **`--mode twolevel` has a live race in `k_fill_l1` — FOUND 2026-08-24, NOT
    fixed, benchmark-only.** `--mode twolevel --verify` misfiles records in
    300-560 of 8192 regions per run, differently every run, in both directions,
    with the total of 77,382,815 exact (`--mode atomic --verify` is exact). Mechanism, from
    code reading: `k_fill_l1` reserves a whole run with one
    `atomicAdd(&cnt[b], nrun)` and gives it back with `atomicSub` when it does
    not fit, but the shared `buf` is never cleared and the flush emits
    `buf[0 .. cnt[b])`, so a third thread taking a slot above a failed thread's
    range leaves a hole below the final count: stale records re-emitted, live
    ones lost, one for one. `k_fill_l2` reserves one slot at a time and never
    subtracts, and shows the fix: write the part of a run that fits and carry
    the remainder. Low priority because the two-level path lost by 2.7x
    (finding 1) and nothing in `--pipeline` reaches it, but the verify gate is
    not in `make check`, so whoever revisits two-level fan-out must fix this
    **before** trusting any number it produces. `k_fill_l1` also keeps the
    32-bit walk (`pl_next`) and its own untuned 144 x 512 grid.
18. **Lanes-per-item for the dense trial-division pass — DO NOT BUILD (finding
    82).** It exists to make slabs below `2^29` affordable, and nothing asks
    for them: a 12 GB card runs `A = 32` at NFS@Home's own shape in 8 slabs of
    `2^29`, the sweep optimum. Its ceiling was ~3% of wall at that geometry
    (finding 78). The recording pass's per-slab tax was already removed by the
    warp recorder (finding 77, `k_td_record_warp`, 56.6 µs fixed + 55 ns per
    candidate against a flat 653 µs).
19. **The August -> September environmental slowdown — PARKED.** A rebuild of
    the exact August commit reproduced `unaccounted` 0.50 -> 7.86 ms/q at c183
    I15e on 2026-09-02 with no source change (finding 88); the CUDA toolkit
    line and the Windows driver were ruled out, leaving the `apt upgrade` of
    2026-08-27 as a coincidence in time. Then: `unaccounted` is host time with
    the GPU idle, not GPU inefficiency (finding 90, `--qspan`), and its size
    swung 6.67 -> 2.83 ms/q overnight on one commit, so it is day-to-day
    variance to characterise (CPU frequency, WSL scheduling, Windows host
    activity), not a commit to bisect. Finding 89 removed two serialisation
    points it exposed (−1.36%). The idle work since (rows 19, 24-26, 33) took
    c135's card idle to 3.6-5.0%. **GPU contention is not this item**: a sieve
    sharing the card runs slowly by design, and `acc/wall` (flat under GPU
    contention, falling under CPU contention) tells the two apart. Do not
    quote `wall - span`'s magnitude: finding 91 could not reconcile it with the
    region timers.
