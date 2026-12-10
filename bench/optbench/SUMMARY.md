# RTX 3070 optimisation round, 2026-12-04/05: summary

Base `8bba396` (`bin/bench.base`) -> development tip `fcef0e9` (`bin/bench.final.fcef0e9`); the commit ids
in this file and in RESULTS.md findings 182-191 are those of the development branch and are not in this
pull request's history. One RTX 3070 (sm_86, 46 SM, 4 MB L2, 8 GB), CUDA 12.8, `GPU_ARCH=native`.
Details: `bench/RESULTS.md` findings 182-191. **Measured on the 3070 only.**

**Not in this pull request, but inside the numbers below.** The development tip also carried two things
that were left out here because they are tuning, not new capability: an sm_86 rule that raises the fill
grid to 589824 blocks when max(rlim, alim) >= 2^26 (finding 184; it applies to c183, c194, AS276, snfs236,
snfs240 and c220, and is worth -5.6..-17.1% on those, so the full-suite table below overstates what this
tree gives there) and the opt-in `--td-stream` (finding 189, default off, +-1.5%). The c110, c135, c143
and c147 rows are below the 2^26 bound and are unaffected by the grid rule. The banded gated side-0 fill
and the two opt-in VRAM flags (`--rec-bytes 2`, `--no-resieve-scan`) were merged after this table and are
described in `bench/RESEARCH_SUMMARY.md`.

## Final suite A/B (3 reps + warm-up, ABBA, quiet host)

`run.sh ab bench.base bench.final.fcef0e9 --reps 3 --warmup 1`, `out/20261205-030801-ab/report.txt`.
`make check` on `fcef0e9`: all gates passed (same 3 SKIPs and must-FAIL control as the baseline).
Wall-based ms per unique relation (`sec_per_urel`), median of 3; ordered by GNFS-equivalent size
(SNFS: 0.56 x difficulty + 30).

| job | GNFS-eq | base | final | delta | steady delta | spread A / B | relations (B verified by base's CPU checker) |
|---|---:|---:|---:|---:|---:|---:|---|
| c110 (whole job) | 110 | 0.0147 | 0.0133 | -9.4% | -12.0% | 0.53 / 0.54% | differ (passes): 7,380,743 -> 7,673,899 uniq, PASS |
| c135 | 135 | 0.0353 | 0.0302 | -14.4% | -16.0% | 0.61 / 0.15% | differ (passes): 2,380,796 -> 2,579,226, PASS |
| c143 | 143 | 0.0512 | 0.0449 | -12.4% | -13.6% | 0.23 / 0.26% | differ (passes): 1,743,903 -> 1,787,493, PASS |
| c147 | 147 | 0.1040 | 0.0848 | -18.4% | -19.9% | 0.16 / 0.17% | differ (passes): 840,272 -> 912,823, PASS |
| snfs236 | ~162 | 0.3379 | 0.2883 | -14.7% | -19.8% | 0.20 / 0.14% | differ (passes): 265,197 -> 286,937, PASS |
| snfs240 | ~164 | 0.5486 | 0.4334 | -21.0% | -22.5% | 0.07 / 0.04% | differ (passes): 173,381 -> 184,564, PASS |
| c183 | 183 | 1.6586 | 1.2212 | -26.4% | -27.0% | 0.30 / 0.09% | identical, PASS |
| c194 | 194 | 3.2033 | 2.1536 | -32.8% | -34.3% | 0.04 / 0.06% | identical, PASS |
| AS276 (C208) | 208 | 9.2954 | 4.7963 | **-48.4%** | -51.0% | 0.21 / 0.20% | identical, PASS |
| c220 | 220 | 14.8434 | 10.5942 | -28.6% | -32.9% | 0.14 / 0.53% | differ (skip, 12 of 312 pairs): 8,765 -> 8,909, PASS |

Geomean -23.5% (steady -25.9%); min/max disjoint on every job; B deterministic across reps.
Relation-changing rows are at fixed `--nq`/range and overstate the skip/passes share of time to
target; c110's measured time to target is below. c220's wall includes 22 s of FB load (steady
-32.9%); the c220 row is measured on our own generated number (`oracle/c220.notes.md`), and the geomean line is adjusted for that row only. Passes add 1-5 s startup at SNFS size (three FB loads).

## c110: time to target and a complete factorisation

Both runs `--qrange 240000: --target-rels`, suite flags, one run each:
bench.base 7,388,363 unique (9,238,159 raw, q to ~700K) in **108.45 s**; bench.final 7,352,223 unique
(9,469,061 raw, q to 672,521) in 99.35 s, ~99.97 s to the base's count (last chunk 58.4K uniq/s):
**-7.8% time to target**. The final run's relations, unmodified, went to msieve (`-t 8`,
`third_party/work/c110-final`) on the first attempt: `-nc1` 51 s (263,398 cycles, need 253,815),
`-nc2` 43 s (matrix 253,378 x 253,604, 90.6 MB), `-nc3` 11 s: **both p55 factors equal
`oracle/c110.factors.txt`**. No relation rejected.

## Changelog (what is in `fcef0e9`)

| commit(s) | change | effect measured at merge (sec/urel, harness) |
|---|---|---|
| `1911a47`, `6819334` | harness + suite (c110, snfs240, c220) | baseline, noise 0.3-0.6% |
| `01bca01` | two-level side-0 fill gate (auto by L2) | with `2ca44b8`: c183 -6.4%, c194 -17.5%, AS276 -7.1% vs base |
| `2ca44b8` | fill in region bands (auto by L2) | (above); small jobs off by rule |
| `a42bdb6` | pl_reduce final half-step once | k_transform -14% (snfs236) |
| `cc13f2b`, `02f995b` | warp meeting point: k_apply thread tier, resieve, sparse apply | with `a42bdb6`: c183 -7.4%, c194 -15.3%, AS276 -29.8%, snfs236 -7.7% |
| `46d413c`..`9bb9009` | q-shape skip, threshold 4 (relation-changing) | time to target c135/c147/snfs236 ~-1.3%, c110 ~0 |
| `ceb8cc5`, `868da5c`, `74378b7` | packed small-sieve table; k_fill_s0_dyn meeting point; coalesced summary build | vs r3: AS276 -5.7%, c194 -5.1%, c147 -2.1%, c110 -1.5%, c183 -1.4%, c143 -1.2%, snfs236 -1.0%, snfs240 -0.9%, c135 -0.3% |
| `c4f0bd8`, `ef6a5b7`..`76c8de7` | shape passes, in-process, default auto (relation-changing) | c110 -1.7..-2.2% time to target vs skip; c135/c147 steady -7%, snfs240 -3% |

## Refuted (finding 190 has the numbers)

Gate shift 2 / 4; `--slab-fill-ahead`; slab 2^28 / 2^30; big grid below lims 2^26; `--fill-threads 64`;
`--no-fill-merge`; evict-first walk loads; batched gated one-slab walk (-0.6%); Montgomery batch
inverse in k_transform; meeting point in fill_walk_thread; 2-per-trip MLP in fill row tier / walk;
`--resieve-rows` at I14; allowance tightening; cheaper cofactor effort; mfb cap 96 / lower mfb;
skip threshold 3 (loses on c110's real duplicates); passes N = 4 / whole-job I14; `--td-stream` as
default; TD stream priority on large jobs (no idle to recover).

## Card-specific risks

- Coarse gate / fill passes key on L2 size: on for 4 MB (and the 3060's 3 MB, 3080/3090's 5-6 MB by
  rule), off on >= 16 MB L2 at current sizes. Untimed anywhere but the 3070.
- Warp meeting points and the packed table are architecture-neutral; their size (AS276 -30%)
  depends on how much L2 bandwidth a card wastes. Expect less on 48 MB-L2 cards.
- Shape passes: the yield gain is geometry (any card); the cost of the wider shapes (I16 J8192 one
  slab, I17 J4096 +14%) and the per-pass setup are 3070 numbers. Off under managed BOINC launches.
- c220 at I16 peaks at 6.9 GB: fits 8 GB, not 6 GB cards.

## Open leads for the next (exploration) phase, ranked

1. **`k_apply` thread tier at I16/I17** (49% of AS276): 8 B entries (device-built reciprocal) or move
   m > region width into a row-walk fill. Largest single kernel in the suite.
2. **`k_fill_merged` latency** (47-80% of one-slab jobs): atomic round trips exposed; needs fewer
   requests per record or a different bucket layout (more MLP per thread was refuted).
3. **FB cache across shape passes** (setup 0.07-2.3 s per pass; snfs236's 80-s band gains 0 wall),
   then **passes at logI 16** (large SNFS) and per-job B/width tuning.
4. **Per-q rectangle adaptation inside one run** (CADO `adjust-strategy`), replacing the pass/chunk
   overheads and the skip (c220 skips 3.8% of pairs at q = 400M).
5. **Dynamic work stealing in non-coarse `k_resieve_scatter`** (21-37% on I13/I14 jobs); ncu first.
6. **Priority rule for TD/resieve streams by job** (a TD-stream experiment, finding 189: +-1.5%; resieve priority +-2.6%).
7. **Slab 2^28 + gate 4 at logI 16 only** (c194 -2.3%, snfs240 I16 -9% in single runs).
8. Mid-size fill grids for lims 16-64M (c147 class); transform batching across two q (~1/3 of
   k_transform, 7% of small-job kernel time).
9. Cross-card confirmation (3060/3080, Ada, 5070) of every rule above before any install.
