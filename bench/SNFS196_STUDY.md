# SNFS-196 sieve, factor-base and filtering study

**17–18 December 2026 · RTX 5070.** The campaign used the 185-digit, 613-bit cofactor of `21011750211566701^13 - 1` in `snfs196.poly` (SNFS difficulty 195.87). Four runs collected about 45M raw relations each.

**M (32M/32M) had the lowest estimated total time. S (16M/16M) produced the smallest matrix.** At 35,549,373 unique pairs, S spent 4.08 minutes longer sieving than M and saved about 28 seconds of projected Lanczos iteration. The estimated totals were **41.22 minutes for M** and **45.00 for S**. B (80M/80M) had the lowest duplicate fraction but took longer than M at every stage. G (CADO GPU) had the most excess after singleton removal.

The [matched q comparison](#matched-q-comparison) addresses a separate question. Could S’s wider q range explain its smaller matrix? At the same count in each of 16 bands, **S still had 23.9% fewer columns and 23.9% fewer nonzeros** than M at a common merge density. This follow-up used smaller inputs and measured matrix sizes only.

## Common settings

- The polynomial is in `work/snfs196-study/snfs196.poly` (`n` = 185 digits, `Y1 = -21011750211566701`, `Y0 = 441493646953273304233968972023402`, `c0..c6 = -1, 3, 6, -4, -5, 1, 1`, `skew = 1.35439`).
- The sievers used `sqside=1`, `q0 = 5,000,000`, `width = 1,000,000`, `logI = 13`, `J = 4096`, `lpbr = 29`, `lpba = 28`, `mfbr = 57`, `mfba = 55`, target `45,000,000` raw relations per run (`las-glas` matched with `-lambda0 58.5/29 -lambda1 56.5/28 -adjust-strategy 0`, `GLAS_SKIP_BOUND=96`, `GLAS_SKIP_COMP=1`).
- The campaign used `msieve -v -t 12 -nc1 -nc2 "target_density=100,120,250 all_matbuild=1 only_matbuild=1"`. Because $x^6 + x^5 - 5x^4 - 4x^3 + 6x^2 + 3x - 1$ is abelian (splitting completely for all $p \equiv \pm 1 \pmod{13}$), `msieve` added about 2.438M free relations per set (2,437,888–2,438,119 at equal U).
- Lanczos ran on an RTX 5070 (`VBITS=128`, `la_defaults.txt`, 11,015 MB free VRAM). Every matrix fit in 560–820 MB of VRAM without streaming.

M, B and S ran the same `cuda-sieve` build with equal rational and algebraic limits of 32M, 80M and 16M respectively. G used CADO GPU `las-glas` at 32M on both sides. U counts distinct normalized `(a,b)` pairs in collection order before free relations. Excess is relations minus ideals after singleton removal, before clique removal.

**How to read the times.** The totals add warm sieve time, an estimate for filtering and building one matrix, and projected Lanczos iteration time from short GPU samples. They exclude startup, Lanczos setup and finishing work, and square root. The campaign timed three density requests together. All matrix dimensions and nonzero counts (nnz) come from actual builds.

## Equal unique count

| Measurement (at equal `U = 35,549,373`) | **M (`32/32M`)** | **B (`80/80M`)** | **S (`16/16M`)** | **G (`las-glas 32/32M`)** |
|---|---:|---:|---:|---:|
| Raw to `U` / duplicate % | `44.59M` / `20.27%` | `43.11M` / **`17.53%`** | `45.11M` / `21.20%` | `46.14M` / `22.96%` |
| Last `q` / warm sieve / wall sieve | `20.24M` / **`35.75 m`** / `36.01 m` | `17.13M` / `37.29 m` / `37.66 m` | `25.00M` / `39.83 m` / `40.05 m` | `23.78M` / `45.63 m` / `46.22 m` |
| Peak GPU VRAM (sieve) | **`2,877 MiB`** | `3,215 MiB` | `2,984 MiB` | `7,455 MiB` |
| Free rels / ideals `>720k` | `2.438M` / `35.21M` | `2.438M` / `35.75M` | `2.438M` / `34.82M` | `2.438M` / **`34.65M`** |
| Excess after singletons (`%` of ideals) | `+4.68M` (`23.68%`) | `+3.97M` (`18.96%`) | `+5.17M` (`27.12%`) | **`+5.38M` (`28.34%`)** |
| High probe stop density / cols / nnz | `100.75` / `1.916M` / `217.6M` | `96.23` / `2.349M` / `257.3M` | **`115.40` / `1.634M` / `206.9M`** | `111.76` / `1.710M` / `210.7M` |
| Requested `d=100` cols / nnz | `1.920M` / `216.9M` | `2.349M` / `257.3M` | **`1.700M` / `192.4M`** | `1.764M` / `199.3M` |
| Estimated filter + build, one density (measured for three) | **`2.97 m`** (`4.44 m`) | `3.67 m` (`5.50 m`) | `3.13 m` (`4.67 m`) | `3.02 m` (`4.51 m`) |
| Lanczos rate / projected iteration (request 250) | `12,796/s` / `2.50 m` | `10,368/s` / `3.78 m` | **`13,375/s` / `2.04 m`** | `13,238/s` / `2.15 m` |
| **Estimated total** | **`41.22 m`** | `44.74 m` (`+8.5%`) | `45.00 m` (`+9.2%`) | `50.80 m` (`+23.2%`) |

At equal U, S kept 204,468 fewer relations than M after singleton removal and had 695,615 fewer ideals to cover. The difference gave S **491,147 more excess relations**. S had 11.5% fewer columns than M at target 100 and 14.7% fewer at their respective high stops. B stopped at 96.23 even when the request was 100.

## As collected at about 45M raw relations

| Dataset | Warm sieve (`q_end`) | Raw → Unique (`dup%`) | Excess (`%`) | High stop (cols / nnz) | Est. filter + build | Projected iteration | **Est. total** |
|---|---:|---:|---:|---|---:|---:|---:|
| **`full_M` (`32/32M`)** | **`37.46 m`** (`21M`) | `46.35M → 36.74M` (`20.72%`) | `+5.48M` (`26.61%`) | `1.832M` / `214.9M` | `4.33 m` | `2.49 m` (`12,250/s`) | **`44.28 m`** |
| **`full_S` (`16/16M`)** | `39.83 m` (`25M`) | `45.11M → 35.55M` (`21.20%`) | `+5.17M` (`27.12%`) | **`1.634M` / `206.9M`** | `3.13 m` | **`2.04 m`** (`13,375/s`) | `45.00 m` (`+1.6%`) |
| **`full_B` (`80/80M`)** | `39.85 m` (`18M`) | `45.62M → 37.34M` (`18.15%`) | `+5.20M` (`23.45%`) | `2.203M` / `240.4M` | `3.48 m` | `3.55 m` (`10,354/s`) | `46.88 m` (`+5.9%`) |
| **`full_G` (`las-glas`)** | `46.14 m` (`24M`) | `46.57M → 35.82M` (`23.07%`) | **`+5.57M` (`29.02%`)** | `1.712M` / `208.4M` | `3.18 m` | `~2.15 m` | `~51.47 m` (`+16.2%`) |

The runs ended at band boundaries, so their final raw and unique counts differ. The `full_G` estimate uses the equal-count G Lanczos projection. There was no separate GPU sample for its full matrix.

## Matched q comparison

The original equal-count sets ended near q = 20.24M for M and 25M for S. The common archive covered **5M ≤ q < 21M**, or 980,742 special-q entries in 16 bands of width 1M. Every one of S’s 30,397,706 distinct pairs in that interval also appeared among M’s 36,740,924. The follow-up used **30,397,706 sieved pairs per input**.

- **S** includes its entire common interval. **M-prefix** takes the same number of pairs in collection order, ending partway through the 17M–18M band.
- **M-a, M-b and M-c** each match S’s number of newly seen pairs in every band. Each draw sampled M uniformly without replacement within a band and kept the selected records in their original order. Seeds were `20261218`, `20261219` and `20261220`. The draws can overlap.
- **M-common** uses M-a’s seed and assigns each shared pair to the first band in which either run saw it. The runs agreed on the first band for 29,756,578 pairs. M saw the other 641,128 earlier. This control changes the quotas for M and leaves S intact.

Msieve found zero duplicates and added 2,437,249–2,437,490 free relations per input. All six inputs reached the target of 70, with actual merge densities of 70.03–70.11. The table reports the final matrices after pruning. The matched row averages the three draws.

| Input | Share assigned to q ≥ 16M | Columns at 70 | Nonzeros at 70 | Reduction in columns for S |
|---|---:|---:|---:|---:|
| S | 24.28% | 2,137,235 | 182,377,680 | — |
| M-prefix | 6.65% | 2,709,238 | 231,300,516 | 21.1% |
| M-a/b/c mean | 24.28% | 2,808,950 | 239,622,717 | **23.9%** |
| M-common | 22.17% | 2,799,677 | 238,890,900 | 23.7% |

Matching S’s band counts **increased** M’s column count by 3.68% relative to M-prefix. The three draws ranged from 2,808,307 to 2,809,337 columns, a spread of 1,030 against an average gap of 671,715 to S. The controls match counts per band and leave the distribution inside each band unresolved. The spread describes sampling from this one archive.

### Where the difference appeared in filtering

| Input | Relations after singletons | Ideals left | Excess | Sets after two-way merge | Highest merge density |
|---|---:|---:|---:|---:|---:|
| S | 17,036,842 | 14,939,877 | 2,096,965 | 4,171,028 | 100.90 |
| M-prefix | 17,130,038 | 15,558,778 | 1,571,260 | 5,380,519 | 91.47 |
| M-a/b/c mean | 17,179,696 | 15,650,828 | 1,528,868 | 5,548,210 | 90.74 |
| M-common | 17,177,798 | 15,644,913 | 1,532,885 | 5,530,127 | 90.75 |

S retained 142,854 fewer relations than the matched M average but had 710,951 fewer ideals. That left **568,097 more excess relations**. The matched M draws stopped at 90.63–90.93, below the second request of 100. At their respective high stops, S had 1,896,482 columns and 216,435,142 nonzeros versus 2,560,015 and 267,909,880 for M on average. Those reductions of 25.9% and 19.2% include the different final densities.

The six filter runs used two CPU threads each and requested densities 70, 100 and 250. They overlapped in time. The 18 builds give no additional GPU timings or solves, and the 23.9% figure applies only to the 30.40M-pair comparison.

## Duplicate history in the later bands

From 5M to 16M, M spent 55.28 µs per new pair and S spent 58.50 µs. Their duplicate fractions were 17.22% and 18.11%. From 16M to 21M, duplicates rose to 30.67% for M and 24.84% for S. S then added pairs to its own collection faster in all five bands, even though M spent less time per raw relation.

**The starting collection explains the reversal.** Of the 7,380,471 pairs S counted as new in the later interval, 640,589 (8.68%) had already appeared in M below 16M. The recount holds the recorded warm times fixed at 678.912 seconds for M and 584.648 seconds for S. Only the set considered previously seen changes.

| Pairs already seen at 16M | M new pairs | S new pairs | M µs/new pair | S µs/new pair |
|---|---:|---:|---:|---:|
| Each run’s own earlier pairs | 8,363,511 | 7,380,471 | 81.18 | **79.22** |
| M’s earlier pairs for both | 8,363,511 | 6,739,882 | **81.18** | 86.74 |
| S’s earlier pairs for both | 9,432,130 | 7,380,471 | **71.98** | 79.22 |
| Empty collection for both | 11,487,912 | 9,436,195 | **59.10** | 61.96 |

Every earlier S pair was already in M, so M’s earlier collection equals the union. Starting with that common history, M took less time per additional pair in all five bands. Each run’s own history remains the relevant count for its original campaign.

## Which side accounted for missing pairs?

For each comparison, every pair from the lower limits appeared in the higher-limit archive over the shared interval. The percentages classify the **missing** pairs by which recorded residual products exceeded the lower run’s MFB. Each pair counts once per row. The upper q endpoints are exclusive. Comparisons involving S stop at 16M here to keep special-q below both algebraic limits.

| Change | Shared q interval | Shared pairs | Missing pairs | Rational only | Algebraic only | Both over | Both fit |
|---|---|---:|---:|---:|---:|---:|---:|
| [C152 H → L](C152_STUDY.md#matched-pairs-before-cleanup) | 8M–18.5M | 43,201,839 | 16,111,099 | 21.39% | **72.36%** | 5.73% | 0.52% |
| B → M | 5M–18M | 31,906,018 | 5,433,204 | **65.86%** | 28.77% | 3.26% | 2.11% |
| M → S | 5M–16M | 23,017,235 | 5,360,178 | 60.73% | 33.58% | 4.80% | 0.89% |
| B → S | 5M–16M | 23,017,235 | 10,146,576 | 61.21% | 29.54% | 8.03% | 1.22% |

The two 2.5× reductions, C152 H → L and SNFS B → M, show opposite patterns. In B → M the rational-only share fell from 70.37% in the first band to 61.97% in the last. The counts show which pairs could fit the exact bounds. They cannot locate the stage at which a missing pair was rejected.

The two SNFS norms looked similar before removing special-q. Across B’s 37,339,222 distinct pairs, the mean log₂ absolute norms were 129.85 rational and 133.28 algebraic. Removing one algebraic special-q lowered the latter to **110.04 bits**. In the C152 pilot near 8M the corresponding means after q removal were **109.92 rational and 159.48 algebraic**. The different balance is consistent with the reversal. These samples cover accepted relations, and the polynomials, sieve areas and prime-power coverage also differed.

## G replay with and without small-prime skipping

Each paired `las-glas` replay covered a q interval of width 20,000. The skip setting changed from `GLAS_SKIP_BOUND=0` to `96` with compensation enabled.

| Band (`nq`) | `skip=0` raw / `µs/raw` | `skip=96` raw / `µs/raw` | Raw drop | `µs/raw` gain | Mean LP `>32M` (shared vs lost) |
|---|---:|---:|---:|---:|---:|
| `early_5M` (`1,290`) | `79,857` / `45.08` | `71,457` / `45.90` | `10.52%` | `−1.82%` (slower) | `2.088` vs `3.003` |
| `mid_14M` (`1,158`) | `50,587` / `60.09` | `45,070` / `61.24` | `10.91%` | `−1.90%` (slower) | `2.110` vs `3.023` |
| `late_23M` (`1,230`) | `45,450` / `69.53` | `40,412` / `71.27` | `11.08%` | `−2.50%` (slower) | `2.121` vs `3.032` |

The skip reduced raw yield and increased time per raw relation by 1.8–2.5% on these bands. In the [C152 replays](C152_STUDY.md#small-prime-skip-replays), time per raw relation fell. Neither study built a full G matrix with skipping disabled. G versus M changes sievers as well, so the full matrix difference cannot be attributed to skipping alone.

## Measured solve for S at target 100

The `eq35p5M_S` matrix at target 100 had 1,699,930 rows, 1,700,103 columns and 192.4M nonzeros (672.7 MB, 562 MB GPU sparse). Iteration took **123 seconds**. Block Lanczos took 132 seconds including setup and finishing, followed by 78 seconds for square root. The solve took **3 minutes 30 seconds** and found the factors on dependency 3. The 2.04-minute projection in the campaign table used the different matrix at density 115.40.

- **`p73`** `7739410675006426353195955376021349936554167916328766227674225939946851033`
- **`p112`** `3024957897311517262955192732037499366814546297779539432902237421876911719048715840530555672397015310043443912779`

## What the density probe showed

At equal U, higher merge stops ranked S, G, M and B in the same order as fewer columns and shorter projected iterations. G had the largest excess, while S reached the highest density. The [C152 results](C152_STUDY.md#what-the-density-probe-showed) also support using the stop to rank inputs within a study. The stop alone gives neither a time estimate nor the fastest density for a particular input.

## Local evidence

- `work/snfs196-study/campaign/` contains the band counts, replay results, filter logs and `solve_S/msieve.log`.
- `work/snfs196-study/review/README.md` and `paired-bands.csv` record the pair counts and duplicate recount.
- `work/snfs196-study/review/matched-q/` contains `method.md`, `first-band.csv`, `filtering.csv`, `matrices.csv`, sample counts and hashes, and the six msieve logs.
