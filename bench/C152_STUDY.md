# C152 sieve and filtering comparison

**Campaign on 17 December 2026, reviewed 18 December · RTX 5070.** H (40M/80M) had the lowest estimated total time. L (16M/32M) produced the smallest matrix at equal unique count. After collecting about 70M raw relations per run, the estimated totals were **87.2 minutes for H, 96.2 for L and 120.7 for G** (CADO GPU). At H’s 67.72 minutes of warm sieve time, L was still 393,589 relations short of parity after singleton removal.

At **55,741,470 distinct pairs** each, L had **39.3% fewer columns** than H at the same density request. The reduction was **43.2%** when each ran to its own highest observed density. L saved 11.05 minutes of projected Lanczos iteration but spent 21.01 minutes longer sieving. The [SNFS-196 follow-up](SNFS196_STUDY.md#matched-q-comparison) tested the separate effect of matching the q distribution. Only two short C152 pilots remained available for that check.

## Three runs on one polynomial

| Run | Siever | Rational and algebraic limits | What we learn |
|---|---|---|---|
| H | cuda-sieve | 40M / 80M | Baseline collection cost and matrix |
| L | Same cuda-sieve build | 16M / 32M | Effect of changing the limits alone |
| G | CADO GPU `las-glas` | 40M / 80M | How a siever with compensated small-prime skipping performs |

All three runs used `~/msieve-polyselect/runs/c152-b4086d3d74317ed8/results/best.poly`, also saved as `work/c152-study/c152.poly`. The settings were algebraic special-q starting at 8M, logI 14, J 8192, LPB 29/30 and MFB 56/59. The nominal survivor allowances were 57.5/60.5 bits before skip compensation. LPB stayed fixed throughout.

**The two changes act at different stages.** The local CADO GPU build (`cado-nfs-public`, `b5ca9c4`) used `GLAS_SKIP_BOUND=96` and `GLAS_SKIP_COMP=1`. It omitted score updates for moduli below 96 and credited their expected log contribution. Surviving candidates still had their small factors recovered before the exact cofactor-size check. Lowering the limits in L left more factors in the products tested against the same MFB. The local CPU `las` default was `skipped=1`. The unrelated cuda-sieve [`--sieve-skip`](../RUNBOOK.md#current-hard-size-limits-and-j-slabbing) removes nonprimitive positions.

## Comparison method

- Collection ended at the first 500k-wide band boundary with at least 70M raw relations. `dedup_daemon` kept the first occurrence of each normalized `(a,b)` pair. U counts those distinct pairs before free relations. Msieve reported zero duplicates in the equal-count inputs.
- The equal-count comparison used the first 55,741,470 pairs in each run, the smallest final U. The full inputs include the last band’s overshoot. Estimates inside a band use linear interpolation. The two equal-time L prefixes were actually filtered.
- The runs used the same msieve build and `-t 12 -nc1 -nc2 "target_density=100,120,250 all_matbuild=1 only_matbuild=1"`. Excess is relations minus remaining ideals after singleton removal, before clique removal. Percentages use the remaining ideals as denominator. Matrix columns and nonzeros (nnz) are measured after pruning.
- **Estimated total** adds warm sieve time, filtering and building one matrix, and projected Lanczos iteration time. Single-density costs exclude the two additional cycle optimization and matrix build passes. The GPU samples covered 57–71 seconds of iteration (`VBITS=128`, `la_defaults.txt`, 11,015 MB free, no streaming). Totals exclude startup, solver setup and finishing work, and square root.

## Equal unique count

| Measurement (at equal `U = 55,741,470`) | **H (`cuda-sieve` 40/80M)** | **L (`cuda-sieve` 16/32M)** | **G (`las-glas` 40/80M, skip=96)** |
|---|---:|---:|---:|
| Unique `U` / raw to `U` / duplicate % | `55.74M` / `66.16M` / **`15.75%`** | `55.74M` / `71.57M` / `22.12%` | `55.74M` / `67.83M` / `17.83%` |
| Last `q` / warm sieve / wall sieve | `17.67M` / **`62.53 m`** / `62.99 m` | `23.00M` / `83.54 m` / `83.96 m` | `19.49M` / `100.40 m` / `101.11 m` |
| Peak GPU VRAM (sieve) | `4,193 MiB` | `4,238 MiB` | `11,316 MiB` |
| Free rels / ideals `>720k` | `121,321` / `59.52M` | `121,321` / **`58.01M`** | `121,321` / `58.17M` |
| Excess after singletons (`%` of ideals) | `+989,914` (`4.19%`) | **`+2,589,584` (`11.66%`)** | `+2,174,306` (`9.27%`) |
| Clique rounds / post-2-way sets | `3` / `11.21M` | **`6` / `6.63M`** | `5` / `8.74M` |
| High probe stop density / cols / nnz | `100.49` / `4,991,431` / `619.0M` | **`123.30` / `2,836,732` / `410.9M`** | `114.10` / `3,762,580` / `513.1M` |
| Common `d=100` cols / nnz / MB | `4,999,308` / `617.9M` / `2,019 MB` | **`3,035,949` / `375.0M` / `1,222 MB`** | `3,939,537` / `486.1M` / `1,586 MB` |
| Est. filter + build, one density (measured for three) | `11.05 m` (`15.16 m`) | **`6.15 m`** (`8.69 m`) | `6.88 m` (`10.14 m`) |
| Lanczos rate / projected iteration (lowest sampled time) | `4,747 dims/s` / `17.52 m` (`d=100.5`) | **`7,826 dims/s` / `6.47 m`** (`d=100`) | `5,984 dims/s` / `10.48 m` (`d=114.1`) |
| **Estimated total** | **`91.1 m`** (`~86.8 m` warm cache) | `96.2 m` (`96.3 m` @ `d=123.3`) | `117.8 m` |

The equal-count H input ran first with a cold page cache. Its initial singleton read took 246 seconds, compared with 43–80 seconds on later runs. The warm-cache equivalent of roughly 6.8 minutes for H filtering and build is an estimate.

### Where the excess came from

Msieve added 121,321 free relations to each input. The first singleton removal pass and its iterations left the following counts.

| Run | Relations left | Ideals left | Excess | More relations than H | Fewer ideals than H |
|---|---:|---:|---:|---:|---:|
| H | 24,612,923 | 23,623,009 | 989,914 | — | — |
| L | 24,806,304 | 22,216,720 | 2,589,584 | 193,381 | 1,406,289 |
| G | 25,624,650 | 23,450,344 | 2,174,306 | 1,011,727 | 172,665 |

**Fewer remaining ideals accounted for 87.9% of L’s excess gain over H. More surviving relations accounted for 85.4% of G’s gain.** G kept 818,346 more relations than L but had 1,233,624 more ideals to cover. These differences describe the counts after singleton removal. Both L and G already had fewer distinct ideals than H going into that step.

## As collected and at equal sieve time

| Dataset | Sieve warm (`q_end`) | Raw / Unique (`dup%`) | Excess (`%`) | High stop / cols / nnz | Est. filter + build | Projected iteration | **Est. total** |
|---|---:|---:|---:|---|---:|---:|---:|
| **`full_H` (40/80M)** | **`67.72 m`** (`18.50M`) | `71.04M` / `59.31M` (`16.50%`) | `+2.66M` (`9.92%`) | `113.46` / `4.085M` / `555.4M` | `6.83 m` | `12.62 m` (`5,394/s`) | **`87.2 m`** |
| **`full_L` (16/32M)** | `83.54 m` (`23.00M`) | `71.57M` / `55.74M` (`22.12%`) | `+2.59M` (`11.66%`) | `123.30` / `2.837M` / `410.9M` | `6.15 m` | `6.47 m` (`7,826/s`, `d=100`) | `96.2 m` (`+10.3%`) |
| **`full_G` (40/80M, skip)** | `104.69 m` (`20.00M`) | `70.42M` / `57.56M` (`18.26%`) | `+3.03M` (`12.17%`) | `117.80` / `3.498M` / `488.1M` | `5.70 m` | `10.35 m` (`5,631/s`) | `120.7 m` (`+38.5%`) |
| **`eqTime68_L`** (=`full_H` time) | `67.72 m` (`20.06M`) | `59.4M` / `47.77M` | `−394k` (`−2.68%`) | **Failed to filter** (`14.31M` vs `14.70M`) | — | — | — |
| **`eqTime62_L`** (=`eq55p7M_H` time) | `62.53 m` (`19.10M`) | `55.5M` / `44.99M` | `−1.13M` (`−9.90%`) | **Failed to filter** (`10.25M` vs `11.38M`) | — | — | — |

At the full endpoints L spent 15.82 more minutes sieving than H. L saved 0.68 minutes on filtering and build and 6.15 minutes on projected iteration. That left H ahead by about 9 minutes. At equal sieve time H had 2,656,259 excess relations versus L’s −393,589 at 67.72 minutes, and 989,914 versus −1,125,848 at 62.53 minutes.

### Cost of extending the q range

Over the same 639,933 special-q entries from 8M to 18.5M, L spent 12.5% less warm time than H and produced 27.2% fewer unique pairs. Duplicate fractions were 18.32% for L and 16.50% for H. In L’s extension to 23M, only 12,539,631 of 18,680,538 raw relations were new. The **32.87% duplicate fraction** in those extra bands lifted L’s cumulative fraction to 22.12%.

At H’s estimated 66.16M raw count, L had spent 76.33 minutes against H’s 62.53 and collected 52.19M unique pairs. L spent another 7.21 minutes reaching 55.74M. Of the 21.01-minute gap, 13.80 minutes went to matching the raw count and 7.21 to matching the unique count.

**The fastest stopping point for H remains open.** Collecting 3.57M more unique pairs cost 5.19 minutes and saved 4.90 minutes of projected iteration. The sum of those stages rose from 80.05 to 80.34 minutes. The singleton read took 51 seconds for full H versus 246 for the shorter input. Cache conditions account for much of the difference in the reported totals.

## What the density probe showed

The probe records the merge density where msieve stopped as spare cycles ran low. This is the weight per cycle during merging. The final matrix can have a different number of nonzeros per column.

Across the five inputs that filtered, higher stops ranked the inputs in the same order as fewer columns and shorter projected iteration. Some inputs are overlapping prefixes. Full H and equal-count G stopped only 0.64 density units apart but differed by 2.14 minutes of projected iteration. **The ranking was more informative than the numerical gap.**

At target 100 the three equal-count matrices averaged 123.39–123.60 nonzeros per column. Within L, moving from 100 to its 123.30 stop cut columns by 6.6% and raised total nonzeros by 9.6%. The two projections, 6.47 and 6.57 minutes, are too close to identify the faster choice from one short sample each. Equal-count H and full G each had only one density timed.

The **63% projected iteration saving** compares L at 100 with H at 100.49. L had 60.8% as many columns and processed 1.65 times as many dimensions per second. A full L solve on that same target-100 matrix took **395 seconds of iteration**, about 7 seconds longer than the projection of 388 seconds. Block Lanczos took 417 seconds including setup and finishing and returned 31 nontrivial dependencies.

## Matched pairs before cleanup

The archived comparison covered **8M ≤ q < 18.5M**. All 43,201,839 distinct L pairs appeared among H’s 59,312,938. That left 16,111,099 H-only pairs. The comparison used each H pair’s recorded factors, including repetitions, to check the residual products under L’s limits. Algebraic special-q stayed below 32M throughout. All shared pairs fit L’s MFB.

| Under L’s limits | H-only pairs | Share |
|---|---:|---:|
| Only algebraic residual exceeds MFB | 11,657,898 | 72.36% |
| Only rational residual exceeds MFB | 3,445,688 | 21.39% |
| Both exceed MFB | 923,149 | 5.73% |
| Both fit MFB | 84,364 | 0.52% |
| **Total** | **16,111,099** | **100.00%** |

**99.48% of the missing pairs would exceed L’s MFB** even if all reached exact trial division. At most 84,364 of these missing pairs could have passed with L’s limits and MFB fixed. Of those pairs, 242 appeared later in L’s extension to 23M. The records cannot identify the actual rejection stage or count pairs missed by both runs. The [SNFS-196 comparison](SNFS196_STUDY.md#which-side-accounted-for-missing-pairs) found the opposite balance between the two sides.

### Work after trial division

Of the 43,201,839 shared pairs, 11,009,331 were complete after trial division in both runs and 20,524,463 needed splitting in both. The remaining **11,668,045 (27.0%)** were complete in H and needed splitting in L. None moved the other way. This classification uses the recorded residuals and the two LPB cutoffs.

The campaign counters cover all raw occurrences, including duplicates, and count unsuccessful candidates in the workload. Survivor averages use rounded per-band logs weighted by special-q count.

| Per special-q in the shared interval | H | L |
|---|---:|---:|
| Two-sided primitive survivors | 21,042 | 10,802 |
| Candidates requiring splitting | 97.74 | 116.80 |
| Relations completed after trial division | 49.96 | 22.10 |
| Relations completed by splitting | 61.04 | 60.55 |
| All raw relations | 111.00 | 82.66 |

L had 48.7% fewer survivors and 19.5% more candidates requiring splitting. The nearly equal raw yields from splitting conceal the change in which pairs took that path.

## Surviving pilot data

The higher pair was fastest per raw relation in the original pilot sweep. The lower pair divides both limits by 2.5. A separate RTX 5070 check on the selected polynomial found the following results in two intervals of width 4,000, one pass each. Costs use cuda-sieve’s `COMPLETE` band time including the cofactor tail and excluding startup.

| Interval start | Special-q entries | H raw | L raw | H µs/raw | L µs/raw | H time saved per raw |
|---|---:|---:|---:|---:|---:|---:|
| 8M | 242 | 31,251 | 23,426 | 52.27 | 61.16 | 14.5% |
| 25M | 270 | 24,049 | 17,718 | 76.12 | 87.17 | 12.7% |

Startup erased almost all of H’s lead on these short processes. With cached factor bases, CADO GPU at 8M took 80.7 µs/raw at 40M/80M and 79.8 at 25M/50M. The higher pair peaked at 11,167 MiB of 12,227 MiB of device memory in 100 ms samples, including desktop use.

The 18 December check counted factors with odd exponent above the same rational and algebraic cutoffs of 40M and 80M for both inputs. Every L pair appeared in H with identical factors.

| Pilot q interval | H distinct | L distinct | H mean count per pair | L mean count per pair |
|---|---:|---:|---:|---:|
| 8,000,000–8,003,999 | 31,246 | 23,422 | 2.2236 | 2.0579 |
| 25,000,000–25,003,999 | 24,049 | 17,718 | 2.2576 | 2.0854 |

Weighting both means by L’s distinct counts in the two intervals gives 2.2382 for H and 2.0698 for L, **7.53% fewer for L**. This checks relation composition over the same q intervals. The full raw bands, deduplicated relation files and filter input copies were unavailable for a C152 matrix build with matched band counts.

## Small-prime skip replays

In the pilot near 8M, CADO with skipping disabled and H shared 31,203 of the 31,251 distinct pairs in their union. Enabling skipping lost 3,622 CADO pairs and gained 38. Of the 3,620 lost pairs also present in H, **L retained 2,370**. The two changes selected different subsets. The H pairs missing from L averaged 2.72 odd-exponent factors above 40M/80M, versus 2.06 for shared pairs.

The campaign also replayed three q intervals of width 10,000 with the same `las-glas` build and `GLAS_SKIP_BOUND` set to 0 or 96.

| Band (`nq`) | `skip=0` raw / `µs/raw` | `skip=96` raw / `µs/raw` | Raw drop | `µs/raw` gain | Mean LP `>40/80M` (shared vs lost) |
|---|---:|---:|---:|---:|---:|
| `early_8M` (`620`) | `79,584` / `93.11` | `70,516` / `77.57` | `11.39%` | `16.69%` | `2.105` vs `3.062` |
| `mid_14M` (`611`) | `65,257` / `109.72` | `57,714` / `90.79` | `11.56%` | `17.25%` | `2.121` vs `3.086` |
| `late_19p5M` (`557`) | `53,132` / `120.83` | `46,791` / `101.30` | `11.93%` | `16.16%` | `2.119` vs `3.086` |

Within `las-glas`, skipping cut raw yield by 11.4–11.9% and warm time per raw relation by 16.2–17.3% in these bands. G’s equal-count matrix gave a 40% shorter projected iteration than H’s. That comparison also changes sievers and the ending q. There was no full G matrix with skipping disabled, so the contribution of skipping to that 40% is unknown. The [SNFS-196 replays](SNFS196_STUDY.md#g-replay-with-and-without-small-prime-skipping) went the other way on time per raw relation.

**Native skip remains deferred for these studies.** Neither campaign tested a native cuda-sieve implementation. The results do not establish a minimum speedup for one.

## Earlier comparisons and local evidence

The earlier C143 comparison found two algebraic large primes in 87.1% of cuda-sieve-only pairs and 50.3% of pairs shared with CADO GPU. In the separate AS1560 sample, 40M/150M saved 17.48% per raw relation relative to 200M/300M. Of 95,882 pairs, 86,468 survived. They averaged 1.00 odd-exponent factors above the original side-specific limits, versus 1.68 for the 9,414 lost. Those measurements used different inputs.

- `work/c152-study/campaign/` holds `bands.tsv` and `dedup_bands.tsv` under each run, `G_skip_replay/replay.tsv`, the filter and GPU timing logs under `filter/`, and `solve_L/msieve.log`.
- `work/c152-study/review/paired-counts.md` records the full pair comparison before cleanup. `review/README.md` records the filtering and timing review. The surviving short runs and `audit.txt` are in `work/c152-study/check.iRDHLYeb/`. The older `pilot_limits.py` used different MFB values and q ranges.
- [Project results](RESULTS.md) findings 99, 107 and 157 cover LPB, the C143 skip comparison and the cost of extending the q range. [Status row 59](STATUS.md#open-experiments-in-order) records the status of the proposed native skip.
- Local AS1560 measurements are in `work/sieve-review-20261215/bounds/` from the 510-q comparison.
- Local CADO GPU source is `~/code/cado-nfs-public/gpu-siever/src/sieve_core_gpu.cu`, in `gpu_prepare`. The local CPU default is in `~/cado-nfs/sieve/las-siever-config.hpp`.
- In `~/msieve_nfsathome`, see `common/filter/merge.c` for the spare-cycle stopping rule and the 10 December C207 entry in `LANCZOS_OPTIMIZATION_NOTES.md` for the three matrices.
