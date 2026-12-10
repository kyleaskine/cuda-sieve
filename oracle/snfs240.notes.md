# snfs240.job — SNFS difficulty 240.8, rational-side special-q

Benchmark job for the top of the 100-250 digit range. It is a throughput
benchmark, not a factoring target: N is the full Cunningham number, not an
unfactored cofactor.

| | |
|---|---|
| N | `2^797 - 1` (Cunningham 2,797-), 240 digits |
| polynomial | `f(x) = x^5 - 8`, `g(x) = x - 2^160` (`8N = (2^160)^5 - 8`) |
| SNFS difficulty | log10(2^800) = **240.8** |
| skew | 8^(1/5) = 1.516 |
| small factors | none below 1e9 (every factor of 2^797-1 is `2k*797+1`; scanned) |

Checked: `(2^160)^5 - 8 == 8N` and `job_to_msieve.sh oracle/snfs240.job DIR`
writes a valid `msieve.fb` (A0 -8, A5 1, R0 -2^160, R1 1).

## Why a quintic and why the rational side

A sextic (`x^6 - 2`, m = 2^133, difficulty 240.2) would be the textbook choice
at 240, but there the two norms are within a few bits of each other
(`estimate_norms.py`: 165.6 alg / 161.0 rat at I15) and the special-q would go
on the algebraic side, i.e. it would exercise nothing the GNFS jobs do not. The
quintic keeps the shape of the RUNBOOK's measured SNFS job
(`376364081347875370546831^11 - 1`, difficulty 235.76, `--sq-side 0`,
`lpbr 31 / mfbr 88`), so it exercises the "Special-q on the rational side
(SNFS)" path and the rational 3LP cofactorisation:

```
python3 oracle/estimate_norms.py --qrange 40 120 --siever 15 oracle/snfs240.job
             q   Alg bits   Rat bits
    40,000,000      136.1      187.1
   120,000,000      140.1      187.9
```

The rational norm is ~48-51 bits larger, so after dividing by q (~26 bits) the
rational side is still the larger cofactor: **special-q on side 0, 3LP on side 0.**
The job carries `lss: 0` for GGNFS-family tools; `bench` does not read `lss`,
so `--sq-side 0` must be passed explicitly.

## Parameters

| key | value | source |
|---|---|---|
| rlim / alim | 134217727 (2^27) | usual SNFS-240 table value (NFS@Home 16e, yafu/factmsieve SNFS tables ~2^27 at 235-245) |
| lpbr / lpba | 32 / 31 | one bit up from the SNFS-236 job on the larger (rational) side |
| mfbr | 92 | 3LP on the special-q side, `< 3*lpbr = 96`; SNFS-236 used 88 at lpbr 31 |
| mfba | 62 | 2LP, `2*lpba` |
| rlambda / alambda | 3.6 / 2.6 | GGNFS convention `mfb/log2(lim)` + slack; **reported only**, bench derives its own allowance |

Widths: mfbr 92 is in the 3-limb class (`<= 96`, RUNBOOK "Cofactorisation").

## Recommended invocation (RTX 3070, 8 GB)

16e-equivalent (GGNFS `gnfs-lasieve4I16e` = `2^16 x 2^15`, A = 31):

```sh
bench/bench --pipeline --cofactor --poly oracle/snfs240.job \
    --sq-side 0 --logI 16 --qrange 40000000: --target-rels 280000000 \
    --relations work/snfs240/msieve.dat
```

Smaller, unslabbed alternative: `--logI 15` (`2^15 x 2^14`, A = 29).

- **q-range**: start at 40M (about rlim/3, as the SNFS-236 job started at 30M),
  open-ended with `--target-rels`. Extrapolated from the SNFS-236
  measurement (46 raw rel/q at I14, q = 30M), the end is expected near
  q ~ 90-100M at logI 16 and ~120M at logI 15. **This is an extrapolation, not
  a measurement**: run `testsieve.sh` (RUNBOOK "Sizing a job first") over a few
  q points in [40M, 150M] before quoting a q-range.
- **Relations target**: ~200-210M unique relations is the usual need at
  lpb 32/31. The RUNBOOK measures ~25% duplicates in this siever's raw SNFS
  output (no factor-base truncation at q), so target **280M raw**. Check with
  msieve `-nc1` (oracle/EXTERNAL_TOOLS.md) rather than trusting the count.
- **Disk**: ~128 bytes per relation, so ~36 GB for msieve.dat at 280M.

## VRAM on an 8 GB card

From the RUNBOOK "Will it fit? VRAM sizing" model,
`VRAM ~ bucket + 33.4 B x (entries_r + entries_a) + 3 x local_area/8 + ~1.45 GB`:

- factor bases: pi(2^27) ~ 7.4M per side -> 33.4 B x 14.8M ~ **0.5 GB**;
- **logI 15** (2^29, unslabbed): bucket ~1.46 GB (C194 measurement; nearly flat
  in lim) + 0.5 + 0.2 + 1.45 ~ **3.6 GB**;
- **logI 16** (2^31): the planner auto-slabs this into 4 slabs of 2^29 (RUNBOOK
  "Current hard size limits and j-slabbing"), so the hot buffers are the
  2^29 ones plus 16 B/entry of walk-continuation state (~0.24 GB). Expect
  roughly **3.5-4.5 GB**. The old unslabbed 16e figure (8.06 GB on the C194)
  would not fit an 8 GB card, so do not force `--slab-j` up to a single slab.

All of this is model, not measurement, for this job. Confirm with the
"device memory, steady state" line of a short completed band (`--nq 20`).
