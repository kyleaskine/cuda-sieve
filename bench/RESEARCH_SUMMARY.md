# What was tried on the RTX 3070, and the verdicts

Everything here was measured on **one RTX 3070** (sm_86, 46 SM, 4 MB L2, 8 GB), CUDA 12.8, with the
suite in `bench/optbench/suite.tsv` (own generated composites and SNFS jobs only). Metric: wall seconds
per unique relation, median of 3 interleaved (ABBA) repetitions after a warm-up, spread 0.04-0.9%.
Methods that change the relation set are compared on unique relations / time to a target. Every kept
change was re-measured by a second run of the harness that was given only the claim, and every relation
of a changed binary was re-checked by the baseline's CPU verifier. Detailed numbers: `bench/RESULTS.md`
findings 182-191, `bench/optbench/SUMMARY.md`. Commit ids quoted there are from the development branch.

## Kept (in this tree)

| change | result | evidence |
|---|---|---|
| two-level side-0 fill gate and region-band fill (`--fill-gate-coarse`, `--fill-passes`, auto by L2 size) | c183 -6.4%, c194 -17.5%, AS276 -7.1%; small jobs off by rule; byte-identical | finding 183 |
| `pl_reduce` final half-step once per warp; warp meeting points in `k_apply`, resieve, sparse apply | k_transform -14% (snfs236); AS276 k_apply 37 -> 19 ms per slab; byte-identical | finding 185 |
| packed small-sieve table, warp-uniform `k_fill_s0_dyn`, coalesced summary build | AS276 -5.7%, c194 -5.1%, c147 -2.1%, c110 -1.5%, others -0.3..-1.4%; byte-identical | finding 186 |
| banded gated side-0 fill (`--fill-gate-passes`, auto by L2; `--fill-gate-rmin` guard) | c183 -15.6%, snfs240 -18.2%, c194 -3.8%, the other jobs within 0.3%; byte-identical; independently re-measured | `bench/STATUS.md` (research round) |
| special-q shape skip (`--q-shape-skip`, default 4; relation-changing) | time to target -1.2..-1.5% on c135/c147/snfs236, 0..-0.24% on c110; threshold 3 loses | finding 187 |
| shape passes in one process (`--q-shape-passes`, default auto in standalone runs; relation-changing) | c135/c147 -7% steady, snfs240 -3%, c110 -1.7..-2.2% time to target | finding 188 |
| opt-in `--rec-bytes 2` and `--no-resieve-scan` (VRAM switches, default path unchanged) | peak VRAM -42% (c183), -38% (snfs240), -6% (c220); output identical; **12-25% slower on small one-slab jobs** and 5-8% on slabbed plans, so not defaults; a single-rep run showed a larger time cost than the 3-rep runs and was not resolved | `bench/optbench/SUMMARY.md`, RUNBOOK |
| benchmark harness and suite (`bench/optbench`), msieve filter / LA / sqrt cost study (`bench/optbench/lafilter`), CPU reference (`bench/optbench/cpu_ref`) | GPU 20.4x CADO `las` on 8 threads at c147, like for like | their READMEs |
| `gpunfs.py`, the one-command driver, its 49 no-GPU tests, two end-to-end transcripts (c100, c110) | factors equal the recorded ones | RUNBOOK, `bench/nfsdriver_tests` |
| negative-leading-coefficient fix in `gpunfs.py` / `job_to_msieve.sh` | a CADO polynomial with a negative leading coefficient (1 of 32 default-budget runs, 29% of the polynomials chosen with a small search budget at c100) ended after the whole job with "sieve more" | RUNBOOK, tests `MsieveFb`, `JobToMsieve` |

## Refuted or not worth building (numbers in `bench/RESULTS.md` and below)

- **Sort-based bucket fill** (generate hits coalesced, sort by region). On this card the fill is bound by
  L2 atomic latency (DRAM 25.6% of peak, L2 59%), not by DRAM partial sectors. Whole 8-byte records:
  21.9 ms against 15.8 ms for the real side-1 fill; 32-bit {region, 2-byte record} keys verified on 210M
  records: 18.9 ms, +19..27% on one-slab fills and +8.5% on a slabbed one. Hybrids (sort only the largest
  or only the mid-size primes) lose at every split.
- **One-sided sieving with GPU batch smoothness** for the other side. Correct (120/120 relations
  reproduced), but the survivor pruning that makes the batch affordable keeps only 72% of the relations
  on c183, and the GPU model puts the batch at 38-158 ms per q against a 10 ms break-even.
- **Tensor cores** for norm initialisation or cofactoring: the ceiling is 1.01-1.05x (the interpolated
  norms already save 5% of wall; `k_apply` is integer-ALU bound).
- **MNFS** and **dynamic skew**: no implementation or estimate exists to build on; per-q rectangle
  adaptation is what the shape skip and passes do (1-4% left at c220 size).
- Smaller items: gate shift 2 and 4, `--slab-fill-ahead`, slab 2^28/2^30, `--fill-threads 64`,
  `--no-fill-merge`, a row-occupancy summary before the fine gate, banding only entries with many hits
  (`--fill-gate-hmin`, slower on c220, removed), Montgomery batch inverse in `k_transform`, more MLP in the
  fill walk, `--resieve-rows` at I14, allowance tightening, cheaper cofactor effort, mfb cap 96, skip
  threshold 3, shape passes N = 4, `--td-stream` as a default. See finding 190.

## Left out of this tree on purpose

Two measured items are tuning, not new capability, and are not included: an sm_86 rule that raises the
fill grid when max(rlim, alim) >= 2^26 (-5.6..-17.1% on c183, c194, AS276, snfs236, snfs240; finding 184)
and the opt-in `--td-stream` (+-1.5%, finding 189). A smaller polynomial-selection budget (5% of the
projected job instead of the driver's 12%) looked better in end-to-end tests at c100 and c110 (about 3-4%)
and inconclusive at c120; the driver here keeps the 12% rule.

## Polynomial selection (`bench/polysel`)

- msieve against CADO on the same wall budget: CADO's polynomial is 3-13% higher in Murphy E and 5-16%
  cheaper to sieve at c110-c150; msieve's GPU stage 1 ties at c135 only. CADO stays the only engine.
- A CUDA port of CADO's root-sieve stage evaluated on our pools: identical polynomials, 3.6x (c110) to 1.8x
  (c150) faster than stock pinned to the P-cores, worth about 1-2% of a job; not adopted. Unpinned stock
  `polyselect_ropt` is bimodal (up to 2x slower in about half the runs), so the driver pins it.

## Not confirmed

All timings are from one RTX 3070. Rules that key on L2 size (the gate and fill bands, the guard
`--fill-gate-rmin 28`) turn themselves off on cards with >= 16 MB L2 and are untested on any other card.
The driver was run end to end only at c100 and c110 (and, in its earlier form, c148); the parameter rows
from c115 up are untested. Several large-job percentages in `bench/optbench/SUMMARY.md` include the two
left-out tuning items above.
