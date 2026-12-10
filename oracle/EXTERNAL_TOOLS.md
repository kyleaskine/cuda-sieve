# External CPU-side NFS tools: CADO-NFS and msieve

Polynomial selection, reference sieving and filtering checks run on the CPU
with stock tools built locally under `third_party/` (git-ignored: nothing in it
is committed; rebuild with the recipe below). Paths are relative to the repo
root. Keep these to `-t 6` / `nice -n 10` on a shared box.

| tool | binary | built from |
|---|---|---|
| GMP 6.3.0 (no system `libgmp-dev`) | `third_party/prefix/{include,lib}` | gmplib.org tarball, sha256 `a3c2b802...8898` |
| CADO-NFS | `third_party/cado-nfs/cado-nfs.py`, binaries in `third_party/cado-nfs/build/local/` (`polyselect/polyselect`, `polyselect/polyselect_ropt`, `sieve/las`, `sieve/makefb`, ...) | `git clone --depth 1 https://gitlab.inria.fr/cado-nfs/cado-nfs.git` (692ecb7, 2026-10-02) |
| msieve (CPU only, no CUDA) | `third_party/msieve/msieve` | `git clone --depth 1 https://github.com/gchilders/msieve_nfsathome` (059b79e, 2026-04-28) |
| helpers | `third_party/bin/cado_polyselect.sh`, `third_party/bin/cado_poly_to_job.sh` | written locally, described below |

## Rebuilding

```sh
TP=$PWD/third_party; mkdir -p $TP/src && cd $TP/src
curl -LO https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz && tar xf gmp-6.3.0.tar.xz
(cd gmp-6.3.0 && ./configure --prefix=$TP/prefix --enable-cxx && make -j6 && make install)

cd $TP && git clone --depth 1 https://gitlab.inria.fr/cado-nfs/cado-nfs.git
printf 'GMP=%s\nbuild_tree="${up_path}/build/local"\n' $TP/prefix > cado-nfs/local.sh
(cd cado-nfs && nice -n 10 make -j6)          # needs python3-requests + flask

git clone --depth 1 https://github.com/gchilders/msieve_nfsathome msieve
(cd msieve && make -j6 all MACHINE_FLAGS="-I$TP/prefix/include" \
   LIBS="-L$TP/prefix/lib -Wl,-rpath,$TP/prefix/lib -lgmp -lm -lpthread -ldl -lz")
```

## (i) Polynomial selection for a new number

CADO picks `parameters/factor/params.cNNN` from N's size. There is no
"stop after polyselect" option, so the helper starts `cado-nfs.py` and kills
it (and its daemonised clients) as soon as the best `.poly` is written:

```sh
third_party/bin/cado_polyselect.sh <N> third_party/work/cNNN/cado 6 tasks.polyselect.admax=2e4
# -> third_party/work/cNNN/cado/cNNN.poly, Murphy E in .../cado.out
```

The extra `key=value` arguments are optional CADO overrides; `admax` about 3x
the params file's value is a cheap extra effort (c110: 5m22s wall at 6
threads, best E 5.407e-06). By hand, the same thing is
`third_party/cado-nfs/cado-nfs.py -t 6 --workdir DIR N [key=value ...]`
followed by stopping it once `DIR/*.poly` exists.

msieve alternative (CPU stage 1 is slow above ~c120):

```sh
cd third_party/work/cNNN && ../../msieve/msieve -v -t 6 -np "1,20000" <N>
# best poly -> msieve.fb in that directory
```

## (ii) CADO `.poly` -> `.job`

A CADO `.poly` already uses the GGNFS key names (`n: skew: c0..cd: Y0: Y1:`),
and `bench --poly` accepts it directly. To make a `.job` carrying the bounds,
copy those keys and map CADO's side 0 (rational) / side 1 (algebraic) bounds:

```sh
third_party/bin/cado_poly_to_job.sh third_party/work/cNNN/cado/cNNN.poly \
    third_party/cado-nfs/parameters/factor/params.cNNN > oracle/cNNN.job
# tasks.lim0 -> rlim, lim1 -> alim, lpb0 -> lpbr, lpb1 -> lpba,
# sieve.mfb0 -> mfbr, sieve.mfb1 -> mfba; I, qmin, rels_wanted as comments.
```

Add `rlambda:` / `alambda:` if GGNFS-family tools will read the job (bench
reports them and does not apply them). Check the result with
`./job_to_msieve.sh oracle/cNNN.job /tmp/x` and, for a GNFS poly,
`F(-Y0, Y1) == 0 (mod N)`.

From an msieve `msieve.fb` instead: `N`->`n`, `SKEW`->`skew`, `Ai`->`ci`,
`R0`->`Y0`, `R1`->`Y1`, `FRMAX`->`rlim`, `FAMAX`->`alim`,
`log2(SRLPMAX)`->`lpbr`, `log2(SALPMAX)`->`lpba`.

## (iii) msieve filtering on the siever's relations

`job_to_msieve.sh` writes `msieve.fb` and `worktodo.ini` from the `.job`; the
relations file must be named (or passed with `-s` as) `msieve.dat` with **no**
`N` header line. Run msieve from inside the directory:

```sh
./job_to_msieve.sh oracle/cNNN.job work/cNNN
cd work/cNNN                              # msieve.dat = bench --relations output
../../third_party/msieve/msieve -s msieve.dat -l msieve.log -nf msieve.fb -t 6 -v -nc1
```

What to read in `msieve.log`:

- **acceptance**: `found N relations` / `skipped N relations with b > 2^32`;
  any `error -N reading relation K` or `relation K is not valid` lines mean
  the siever wrote something msieve rejects (run `bench --check-relations`).
- **duplicates**: `found D hash collisions in R relations` then
  `found D duplicates and U unique relations`; duplicate rate = D/R (the
  RUNBOOK expects ~16% GNFS, ~25% rational-side SNFS from this siever).
- **matrix**: `-nc1` succeeds when it prints `found X cycles, need Y` with
  X >= Y and writes `msieve.dat.cyc`. Too few relations shows instead as
  `filtering wants N more relations` (sieve more; do not tune). `-nc2` then
  prints `matrix is R x C (... MB) with weight ...` and
  `recovered K nontrivial dependencies`.
- msieve **appends its free relations to msieve.dat** on the first `-nc1`; a
  rerun after adding relations re-reads them, so counts are not raw siever
  output after that. Delete `msieve.dat.*` (not `msieve.dat`) between reruns.
- `-nc2` (linear algebra) and `-nc3` (square root) also work in this CPU-only
  build (c110: 44 s + 21 s at 6 threads); `-nc2` gets slow on CPU above ~c130.

Reference run (c110, relations from CADO `las` itself, not this siever):
see `oracle/c110.notes.md`.
