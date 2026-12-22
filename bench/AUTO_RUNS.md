# `--auto` end-to-end runs

**Five complete GNFS factorizations driven by `bench --auto`, 20–21 December 2026, RTX 5070, `1c1a229e`.** Run by `~/code/cuda-factor`, one job directory each under `~/code/cuda-factor/jobs/`. Every one factored on the first attempt. Every one also stopped msieve's merge short of the requested `target_density=150`, four of them between 94 and 99.

**The low stops are not near a filtering failure.** All five entered the merge with **+5.30% to +11.76% excess after singleton removal**, against a cliff at excess ≤ 0 and the finding-99 corpus of accepted GNFS matrices at **p10 +1.5% / p50 +3% / p90 +5%**. The two C152 inputs that failed to filter were at −2.68% and −9.90% ([finding 192](RESULTS.md#finding-192--c152-and-snfs-196-filtering-studies)). The two runs that stopped in the 90s are at the p90 of accepted practice — the tight end, not the failing end — **about 6% of relations above the cliff**, at the `0.86–0.90` excess points per 1% of unique relations that C152's two short prefixes measured.

**The merge stop is a thermometer for relation supply, not a cost.** Across the four jobs at `lpb` 28–30 the stop is linear in excess:

> **`TD_stop = 80.2 + 3.31 × excess%`** (R² = 0.984, residuals ≤ 1.5 density units)

Extrapolated to zero excess it reads 80, which is about where a matrix stops being buildable. `c116` (`lpb` 26/27, 2LP, 533k columns) sits 12 units below that line, so the intercept is regime-dependent and the fit should not be carried outside `lpb` 28–30 GNFS without more points.

**What moved between the five was the duplicate rate, not the relation requirement.** The raw-relation target was met to within 0.1% on all five, but the realized unique fraction came in **2.0 to 6.3 points below plan on four of five, never above**, and that shortfall explains the excess spread:

> **`excess% = 12.35 + 1.13 × uniq_miss(pt)`** (R² = 0.914, all five jobs)

So the knob that put two runs in the 90s is `ufrac` in `autoparam.c`, not `target_rels` — and the defect is specific: **its span slope is `−6.5` points per `ln(span)` where finding 99's own GNFS corpus measured `−14.19`.** Restoring the corpus slope and re-anchoring the level fits all five to 1.0 pt RMS.

## The five runs

| | `c116` | `c137` | `c139` | `c141` | `c149` |
|---|---:|---:|---:|---:|---:|
| Digits (GNFS, deg 5) | 116 | 137 | 139 | 141 | 149 |
| `rlim` / `alim` | `7M` / `11M` | `18M` / `27M` | `19M` / `28M` | `21M` / `30M` | `29M` / `44M` |
| `lpbr` / `lpba` | `26` / `27` | `28` / `29` | `28` / `29` | `28` / `29` | `29` / `30` |
| `mfbr` / `mfba` | `50` / `53` | `54` / `57` | `54` / `57` | `54` / `57` | `56` / `59` |
| `logI` / `J` (area) | `13` / `2048` (`2^24`) | `13` / `4096` (`2^25`) | `13` / `4096` | `13` / `4096` | `14` / `8192` (`2^27`) |
| `qmin` → `qmax` (span) | `1.10M` → `2.05M` (`1.86x`) | `3.0M` → `9.45M` (`3.15x`) | `3.0M` → `10.79M` (`3.60x`) | `4.0M` → `14.13M` (`3.53x`) | `5.5M` → `13.87M` (`2.52x`) |
| Special-q entries | `66,599` | `413,969` | `496,814` | `635,099` | `521,565` |
| Raw relations (target) | `9.557M` (`9.5M`) | `36.066M` (`36M`) | `37.007M` (`37M`) | `37.011M` (`37M`) | `69.017M` (`69M`) |
| Unique sieved + free | `8.424M` + `62k` | `28.028M` + `122k` | `29.157M` + `121k` | `28.770M` + `122k` | `56.582M` + `122k` |
| **Realized / planned unique %** | **`88.1`** / `88` | **`77.7`** / `84` | **`78.8`** / `83` | **`77.7`** / `83` | **`82.0`** / `84` |
| Sieve wall | `102 s` | `949 s` | `1,103 s` | `1,451 s` | `3,072 s` |

`qmax` is reconstructed from `qmin` and the special-q count at ~1 root per prime; it is not in the logs. Polynomial selection is excluded (`165–201 s` where recorded).

## Filtering and linear algebra

| | `c116` | `c137` | `c139` | `c141` | `c149` |
|---|---:|---:|---:|---:|---:|
| Ideals kept (`> filtmin`) | `8.645M` | `30.109M` | `30.608M` | `30.645M` | `58.515M` |
| **Excess after singletons** | **`+11.76%`** | **`+5.30%`** | **`+8.30%`** | **`+5.35%`** | **`+11.10%`** |
| **Merge stop (requested 150)** | **`94.49`** | **`97.40`** | **`106.17`** | **`99.00`** | **`117.71`** |
| Spare cycles / largest step | `1,174` / `336` | `1,536` / `428` | `1,844` / `492` | `1,107` / `449` | `1,990` / `565` |
| Matrix columns | `533,173` | `2,105,463` | `1,957,938` | `2,353,193` | `3,109,043` |
| Sparse weight (per col) | `42.1M` (`79.00`) | `175.2M` (`83.22`) | `174.6M` (`89.16`) | `198.3M` (`84.26`) | `308.6M` (`99.27`) |
| Lanczos iterations / wall | `4,189` / `25 s` | `16,548` / `203 s` | `15,387` / `186 s` | `18,493` / `252 s` | `24,433` / `488 s` |
| Dependencies tried / sqrt | `1` / `11 s` | `1` / `35 s` | `2` / `67 s` | `2` / `98 s` | `5` / `415 s` |
| msieve total / share of wall | `102 s` / `50%` | `386 s` / `29%` | `404 s` / `27%` | `542 s` / `27%` | `1,280 s` / `29%` |

**Post-processing is a quarter to a third of the wall on every job from C137 up.** The plan currently projects sieve time only.

**Block Lanczos on this card runs at a fixed rate in `iterations × nonzeros`:** `70.0`, `69.2` and `68.7` seconds per `1e15` on the three `logI 13` jobs (±1%), `64.7` on `c149`, and `142` on the 533k-column `c116` where fixed costs dominate. Iterations are `columns/128` (`VBITS=128`). That is enough to project the solve from the plan's own parameters, once the matrix size is estimated.

**The square root has become a real term.** It is `~83 s` per dependency at C149 and the number of dependencies needed is luck: `c149` wanted five, for `415 s` — **32% of that job's whole 21:20 msieve stage**, and 85% of its 488 s of Lanczos iteration on its own. `c141` wanted two, `c137` one. The split for `c149` is `377 s` filtering, `488 s` iteration, `415 s` square root.

## How far the cliff is

The density line reports two numbers that look like a margin and are not one. `1,107 spare cycles left, and a merge step used up to 449` is the stopping rule firing, not a near miss: msieve-nfsathome halts the merge while the remaining excess is still a multiple of the largest step it has taken, and that multiple was **2.5x to 3.8x** on all five. Every run stopped the same way, for the same reason, with the designed buffer in hand. The number that varies with supply is the density it reached.

Converting excess into relations takes a measured slope, and C152's two short prefixes supply it: `+16.7%` and `+23.9%` more unique pairs lifted that input from `−2.68%` and `−9.90%` excess to `+11.66%`, i.e. **`0.86` and `0.90` excess points per 1% of unique relations**. At that slope:

| Excess at merge | `+5.30%` (`c137`) | `+5.35%` (`c141`) | `+8.30%` (`c139`) | `+11.10%` (`c149`) | `+11.76%` (`c116`) |
|---|---:|---:|---:|---:|---:|
| Relations above excess 0 | `~6.0%` | `~6.1%` | `~9.4%` | `~12.6%` | `~13.4%` |

One local probe agrees. While testing the extend path on 21 December, a deliberately short C116 input of `8.03M` raw (`7.26M` unique, `16.1%` below the `c116` run's unique count) failed to filter outright — `filtering wants 1000000 more relations`, reported **14 seconds in**, during singleton removal and before any merge (the five successful runs reached their own excess line in 41–178 s). Read against `c116`'s `+11.76%`, that bounds the same slope at `≥ 0.73` points per 1%. That job directory has since been removed, so this is a note of what was seen rather than a record that can be re-read.

**A hard failure is therefore cheap and early, and a marginal success is the expensive case:** a job that lands at `+1%` excess does not fail, it merges to a stop near 83 and says nothing.

## Why the stops differed: the span slope is less than half of what finding 99 measured

The shipped model is

```c
ufrac = 0.84 - 0.012 * (lp_hi - 30) - 0.065 * log(span / 2.5);   /* autoparam.c */
```

Its `lpb` slope matches [finding 99](RESULTS.md)'s GNFS fit (`−1.2` against the corpus's `−0.98` pt per rung). **Its span slope is `−6.5` pt per `ln(span)` against the corpus's `−14.19`** — the corpus's own number, from 34 GNFS jobs, is more than twice as steep as the one `autoparam.c` carries. That is the whole error. The shipped model is right at `c116`'s narrow `1.86x` band (and only because the `0.88` clip catches it), and drifts further optimistic the wider the band gets:

| | `c116` | `c137` | `c139` | `c141` | `c149` |
|---|---:|---:|---:|---:|---:|
| Span | `1.86x` | `3.15x` | `3.60x` | `3.53x` | `2.52x` |
| Realized unique % | `88.14` | `77.71` | `78.79` | `77.73` | `81.98` |
| Shipped `ufrac` | `88.00` | `83.70` | `82.83` | `82.96` | `83.95` |
| **Miss** | `−0.1` | **`+6.0`** | **`+4.0`** | **`+5.2`** | **`+2.0`** |
| Finding-99 slopes, level `123.95` | `88.68` | `79.25` | `77.35` | `77.63` | `81.43` |
| **Residual** | `−0.5` | `−1.5` | `+1.4` | `+0.1` | `+0.6` |

**Keep the corpus's slopes and re-anchor only the level: all five then fit to 1.0 pt RMS, 1.5 pt worst case.** The level cannot be taken from the corpus — finding 99 says so outright ("only the slope enters the rankings, so they are safe; the level does not"), and the gap is visible here: its sheet-level intercept of `114.0`, raised by the ~19 pt sheet-to-msieve offset that finding documents, predicts `86.4–97.7%` for these jobs, a consistent `8.5–10.6` pt too high. Our bands sit entirely below `alim` (`q` of `3–14M` against `alim` `27–44M`), which is the regime finding 99 identifies as the *more* duplicated one — a small `q` leaves a larger cofactor, so a second band prime is likelier and the relation is found again. The five residuals show no trend in `qmax/alim`, so for now this is a flat level difference, not a slope the corpus is missing.

**Five jobs can anchor a level, not calibrate a slope.** They are all GNFS, all 2LP on both sides, all algebraic special-q below `alim`, all one card, and all at `1.86–3.60x` span — narrower than the corpus's own range, so `−14.19` is being extrapolated down into it. `123.95` is what these runs say; more runs, and any SNFS or 3LP run, should move it.

The mechanism behind the span term also suggests a better regressor than `ln(span)`: a relation is a duplicate when its special-q-side norm holds a second prime inside the band, so the expected duplicate count goes as the band's share of the prime measure, `lnln qmax − lnln qmin`. Over these five that ratio (`dup / Δlnln`) holds to ±9% — `2.71`, `3.01`, `2.58`, `2.79`, `3.11` — across a 1.9x range of band measure. As a model, `ufrac = 1 − 2.84 × Δlnln` fits these five to 1.4 pt RMS with one fitted coefficient and no `lpb` term, against 1.0 pt for the corpus form above. Worth testing on the corpus, not worth swapping in on five points.

## What this says about the auto path

1. **Watch excess, not the merge stop.** Excess after singleton removal is linear in relation supply, is what the cliff is defined on, and msieve prints it **41 to 178 seconds** into filtering, 17 to 151 seconds before the density line. The stop density is a 3.3x-amplified, regime-shifted view of the same quantity, arriving later.
2. **Extending on failure alone is too late a trigger.** A job that lands at +1% excess does not fail; it builds a larger, lighter matrix and says nothing. An extend threshold near **+4% excess** would catch that case, and the measurement is already on the log before the expensive stages start.
3. **Do not sieve more to raise the stop.** C152's density probe moved one input's stop from 100 to 123.3 for 6.6% fewer columns and 9.6% more nonzeros — a projected iteration change (6.47 against 6.57 minutes) inside its own sampling error. On `c141`, buying 5 points of excess would cost about 6% more relations (`~87 s` of sieve) to save nothing measurable downstream. The reason to hold margin is the cliff, not the matrix.
4. **The relation-requirement model is doing its job.** Five of five factored, and the raw target was hit to 0.1%. The weak link is the unique fraction, and it is weak in the unsafe direction on every job but one.

## Open and cheap

- **Refit `ufrac`, once there are more runs.** Kyle's call, 2026-12-21: the direction is settled — finding 99's `−14.19` span slope, level anchored on completed runs (`123.95` from these five) — but five jobs is too thin to change the shipped coefficient on, so collect auto runs first. The `lnln` band measure is the better regressor to test against the 203-job corpus when the file is open.
- **Price the stop directly.** The `.dat` files for these runs are still on disk. Re-filtering one of them with `target_density=90` and timing the solve against the run's own matrix would settle what a stop in the 90s actually costs, which is currently inferred from C152's probe rather than measured here.
- **Project post-processing in the plan.** Matrix columns from the excess model, iterations from `columns/128`, solve from the measured `69 s / 1e15`, plus a square-root term of two dependencies' worth. Sieving is only about 70% of the wall once a polynomial is in hand.
- **A mid-sieve duplicate probe.** Keeping every relation whose `(a,b)` hash falls in a fixed 1/64 of the space gives an unbiased duplicate rate during the band for the cost of one hash per relation, which would close the loop on `ufrac` before the sieve ends instead of after filtering.

## Related

- [Finding 99](RESULTS.md) — the 1,437-job GNFS corpus, the `uniq/start_ideals` bar (p10 1.015 / p50 1.03 / p90 1.05) and the target densities NFS@Home ran (110–128).
- [Finding 192](RESULTS.md#finding-192--c152-and-snfs-196-filtering-studies), [C152_STUDY.md](C152_STUDY.md), [SNFS196_STUDY.md](SNFS196_STUDY.md) — the same merge-stop probe used as a ranking signal, the two filtering failures at negative excess, and the cost of extending a q range.
- [RUNBOOK.md](../RUNBOOK.md#automatic-parameter-selection---auto) — what `--auto` derives and in what precedence.
