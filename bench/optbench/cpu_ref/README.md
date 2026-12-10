# CADO `las` CPU reference against the GPU siever on c147 (RTX 3070 host, 2026-12-05)

Question: how fast is the GPU siever compared with CADO-NFS's own CPU siever on the same
special-q? c147 is our own generated composite (`oracle/c147.job`); algebraic-side special-q,
q from 22,000,000 to 22,137,500 (8,112 q).

## Result
- **CADO `las`**, `-I 14`, 8 threads (of 16): 843,272 unique relations in 1549 s = 544 unique rel/s
  (five contiguous chunks of 27,500, 299-318 s each; `las_run.sh`).
- **GPU siever, `--q-shape-passes off`** (closest to a fixed I=14): 831,139 unique in 75.0 s =
  11,082 rel/s, **20.4x** `las`, like for like. The GPU found 97.2% of `las`'s relations and `las`
  found 98.6% of the GPU's (`compare.py`).
- **GPU siever, default settings** (3 shape passes at logI 14, 15, 16): 925,532 unique in 77.4 s =
  11,963 rel/s, **22.0x**; the wider passes find 173,835 relations that an I=14 `las` cannot.
  Use 20.4x as the like-for-like figure.

| | wall s | raw | unique | unique/s |
|---|---:|---:|---:|---:|
| `las`, 8 threads, I=14 | 1549.3 | 844,472 | 843,272 | 544 |
| GPU, default (3 shape passes) | 77.37 | 927,083 | 925,532 | 11,963 |
| GPU, passes off | 75.0 | 832,290 | 831,139 | 11,082 |

## Not equalised, and one run each
- `las`'s default lambdas (0.3 + mfb/lpb, from `sieve/las-norms.cpp`), ECM effort and basis-reduction
  convention differ from the GPU's own allowance; the factor bases come from `makefb` and `fbgen_gpu`
  with the same bounds.
- `las` wall excludes startup; the GPU's includes startup and the factor-base load.
- `las` used 8 of 16 cores; at most 2x more with 16 threads, so the GPU stays at least about 10x a
  full-machine `las`.
- Not tried: `las -I 15/16` on the stretched lattices, `-adjust-strategy 2`.

## Reproducing
`makefb -poly c147.poly -lim 33500000 -maxbits 14 -t 2 -out raw/c147.roots1.gz`, then
`las_run.sh Q0 Q1 raw/c147.cN` per chunk and the GPU runs with the suite's c147 flags
(`run.sh cmdline BIN --jobs c147`, `--qrange 22000000:22137500`), then `python3 -I compare.py`
from this directory (it reads `raw/c147.c?.rels`, `raw/c147.gpu.rel`, `raw/c147.gpuoff.rel`).
