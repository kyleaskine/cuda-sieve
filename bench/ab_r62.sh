#!/usr/bin/env bash
# ab_r62.sh -- TEMPORARY cross-card A/B for:
#   1) STATUS row 62 (findings 172-175): k_cofac_ecm (warp-converged ECM with
#      record refill and late-round lane groups) vs the commit before it.
#   2) STATUS row 54 (fill-grid mechanism): holds the winning 589824 x 32 grid
#      fixed and compares ordered tiles vs bijectively tile-permuted primes
#      (with the small-prime prefix p < 500K pinned at the front to rule out
#      the small-prime tail confounder), alongside the 4608 grid-stride
#      baseline and a 4608 counter-fed ascending-order grid; plus optional
#      quick nsys/ncu fill diagnostics if available on the host.
# Delete this file once its Ada/Ampere results are in RESULTS.md.
#
# Builds all arms for THIS card (GPU_ARCH=native) in throwaway git worktrees
# under $AB_DIR (default work/ab_r62 in the repo: gitignored, survives a WSL
# restart; cached by commit / patch hash), so bench/bench is never touched:
#   OLD  -b REV (default: auto-detected parent of the commit that introduced
#        k_cofac_ecm, so committing doc/script edits on top of Row 62 works
#        with zero flags), or -o BINARY
#   NEW  HEAD, or -n BINARY
#   R54  HEAD + Row 54 lab patch (applied only inside its throwaway worktree)
#
# Jobs:
#   Row 62 (-j, default "AS276 c194 de222b73 c135"):
#     AS276     oracle/AS276.job, I16 3LP algebraic, 150 q
#     c194      oracle/c194.job,  I16 3LP algebraic,  60 q
#     de222b73  /tmp/ggnfs-client/files/de222b73... (if present)
#     c135      oracle/c135.job,  I13 2LP
#   Row 54 (-J, default "c194 de222b73"; skipped if files missing):
#     4 arms rotated in a Latin square each round, --no-tuned, byte-identical:
#       g4608    NEW --fill-blocks 4608   (grid-stride baseline)
#       g589824  NEW --fill-blocks 589824 (ordered 1-prime/thread winning grid)
#       perm     R54 --fill-blocks 589824 (p < 500K pinned, rest tile-permuted)
#       ctr      R54 --fill-blocks 4608   (p < 500K 1-tile/blk, rest counter-fed)
#
# Usage: bash bench/ab_r62.sh [-r ROUNDS] [-b BASE_REV] [-o OLD_BIN] [-n NEW_BIN]
#                             [-j "R62_JOBS"] [-J "R54_JOBS"] [-R all|62|54]
# Env: AB_DIR, RUN_TIMEOUT (1800), FORCE=1, R54_TILE (4 blks = 128 primes),
#      R54_CHUNK (8 blks = 256 primes), R54_PIN_P (500000), SKIP_PROF=1.
# Refuses with a CUDA NFS@Home client running (FORCE=1 overrides).
# CUDA_DEVICE_ORDER=PCI_BUS_ID. Everything printed also goes to
# $AB_DIR/ab_r62.<host>.<time>.log. Exits nonzero on any failed build/run,
# unparsable result, or relation mismatch (missing optional nsys/ncu is non-fatal).
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd) || exit 1
ROUNDS=4; BASE=; OLDBIN=; NEWBIN=
JOBS="AS276 c194 de222b73 c135"
R54_JOBS="c194 de222b73"
RUN_MODE="all"
while getopts r:b:o:n:j:J:R:h opt; do
  case $opt in
    r) ROUNDS=$OPTARG ;; b) BASE=$OPTARG ;; o) OLDBIN=$OPTARG ;;
    n) NEWBIN=$OPTARG ;; j) JOBS=$OPTARG ;; J) R54_JOBS=$OPTARG ;;
    R) RUN_MODE=$OPTARG ;; *) sed -n '2,42p' "$0"; exit 2 ;;
  esac
done
case $RUN_MODE in
  all|62|54) ;;
  *) echo "bad -R mode: $RUN_MODE (expected all, 62, or 54)"; exit 2 ;;
esac
DO_R62=0; DO_R54=0
[ "$RUN_MODE" = all ] || [ "$RUN_MODE" = 62 ] && DO_R62=1
[ "$RUN_MODE" = all ] || [ "$RUN_MODE" = 54 ] && DO_R54=1

R54_TILE=${R54_TILE:-4}
R54_CHUNK=${R54_CHUNK:-8}
R54_PIN_P=${R54_PIN_P:-500000}
SKIP_PROF=${SKIP_PROF:-0}

W=${AB_DIR:-$REPO/work/ab_r62}; mkdir -p "$W" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
W=$(cd "$W" && pwd)       # runs cd into $W: every path must be absolute
for v in OLDBIN NEWBIN; do
  if [ -n "${!v}" ]; then
    [ -x "${!v}" ] || { echo "not an executable: ${!v}"; exit 2; }
    printf -v "$v" '%s' "$(cd "$(dirname "${!v}")" && pwd)/$(basename "${!v}")"
  fi
done
LOG=$W/ab_r62.$(hostname).$(date +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
fail=0

cuda_client() { ps -eo args | grep -v grep | grep -E 'ggnfs-sieve-client|run-cuda-client' |
                grep -qE 'run-cuda-client|engine=cuda|cuda-bench'; }
if cuda_client && [ -z "${FORCE:-}" ]; then
  echo "REFUSE: an NFS@Home CUDA client is running; stop it first (or FORCE=1)"; exit 2
fi
others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
[ -n "$others" ] && echo "WARNING: other compute processes on the card: $others"

# Embedded Row 54 lab patch: applied ONLY inside a throwaway git worktree.
r54_patch_py() {
cat <<'PYEOF'
import sys, pathlib

wt = pathlib.Path(sys.argv[1])
bk_p = wt / "bench" / "bench_kernels.cu"
pc_p = wt / "bench" / "pipeline.cuh"

bk = bk_p.read_text()
pc = pc_p.read_text()

def rep(text, old, new, expected=1, name=""):
    c = text.count(old)
    if c != expected:
        raise SystemExit(f"r54 patch anchor mismatch ({name}): expected {expected}, got {c}")
    return text.replace(old, new)

r54_kernels = r'''/* ---- Row 54 lab kernels (throwaway worktree only) ---------------------- */
__device__ __forceinline__ uint32_t r54_perm_idx(uint32_t x, uint32_t M)
{
    if (M <= 1u) return 0u;
    const uint32_t bits = 32u - __clz(M - 1u);
    const uint32_t lb = (bits + 1u) >> 1;
    const uint32_t rb = bits - lb;
    const uint32_t lmask = (1u << lb) - 1u;
    const uint32_t rmask = (1u << rb) - 1u;
    /* 6-half-round unbalanced Feistel over [0, 2^(lb+rb)) with cycle-walking
     * onto [0, M): exact bijection on [0, M), < 2 expected tries, zero memory. */
    do {
        uint32_t L = x >> rb;
        uint32_t R = x & rmask;
        #pragma unroll
        for (uint32_t r = 0; r < 3u; r++) {
            uint32_t f1 = (R ^ (0x9e3779b9u * (2u * r + 1u))) * 0x85ebca6bu;
            f1 ^= f1 >> 13;
            L ^= f1 & lmask;
            uint32_t f2 = (L ^ (0x9e3779b9u * (2u * r + 2u))) * 0xc2b2ae35u;
            f2 ^= f2 >> 13;
            R ^= f2 & rmask;
        }
        x = (L << rb) | R;
    } while (x >= M);
    return x;
}

template <int RECBYTES, bool SLABBED = false, bool INDEX = false>
__global__ void k_fill_atomic_r54_perm(const plat_t *__restrict plat,
                                       const uint8_t *__restrict logp,
                                       uint32_t n, uint32_t xmax, int logI,
                                       int log_region,
                                       uint32_t *__restrict cursor,
                                       uint8_t *__restrict out, bklay_t lay,
                                       uint32_t *__restrict overflow,
                                       const uint64_t *__restrict walk_cur,
                                       uint64_t *__restrict walk_next,
                                       int sieve_skip, uint32_t j_base,
                                       const uint32_t *__restrict gate,
                                       int gate_shift,
                                       uint32_t *__restrict index,
                                       uint32_t icap, uint32_t ibase,
                                       uint32_t *__restrict index_ovf,
                                       int skip57,
                                       uint32_t pin_blk, uint32_t tile_blks)
{
    const uint32_t bsz = blockDim.x;
    const uint32_t nb_work = (uint32_t)(((uint64_t)n + bsz - 1u) / bsz);
    if (pin_blk > nb_work) pin_blk = nb_work;
    if (!tile_blks) tile_blks = 1u;
    const uint32_t rem = nb_work - pin_blk;
    const uint32_t M = rem / tile_blks;
    const uint32_t tail_start = pin_blk + M * tile_blks;
    for (uint64_t b = (uint64_t)blockIdx.x; b < nb_work; b += (uint64_t)gridDim.x) {
        uint32_t pb = (uint32_t)b;
        if (pb >= pin_blk && pb < tail_start) {
            const uint32_t rel = pb - pin_blk;
            const uint32_t tile = rel / tile_blks;
            const uint32_t off = rel - tile * tile_blks;
            pb = pin_blk + r54_perm_idx(tile, M) * tile_blks + off;
        }
        const uint64_t k = (uint64_t)pb * bsz + threadIdx.x;
        if (k < n)
            fill_walk_thread<RECBYTES, SLABBED, INDEX>(
                k, 1ull, plat, logp, (uint32_t)k + 1u, xmax, logI, log_region,
                cursor, out, lay, overflow, walk_cur, walk_next,
                sieve_skip, j_base, gate, gate_shift,
                index, icap, ibase, index_ovf, skip57);
    }
}

template <int RECBYTES, bool SLABBED = false, bool INDEX = false>
__global__ void k_fill_atomic_r54_ctr(const plat_t *__restrict plat,
                                      const uint8_t *__restrict logp,
                                      uint32_t n, uint32_t xmax, int logI,
                                      int log_region,
                                      uint32_t *__restrict cursor,
                                      uint8_t *__restrict out, bklay_t lay,
                                      uint32_t *__restrict overflow,
                                      const uint64_t *__restrict walk_cur,
                                      uint64_t *__restrict walk_next,
                                      int sieve_skip, uint32_t j_base,
                                      const uint32_t *__restrict gate,
                                      int gate_shift,
                                      uint32_t *__restrict index,
                                      uint32_t icap, uint32_t ibase,
                                      uint32_t *__restrict index_ovf,
                                      int skip57,
                                      uint32_t pin_blk, uint32_t chunk_blks)
{
    const uint32_t bsz = blockDim.x;
    const uint32_t nb_work = (uint32_t)(((uint64_t)n + bsz - 1u) / bsz);
    if (pin_blk > nb_work) pin_blk = nb_work;
    if (!chunk_blks) chunk_blks = 1u;
    uint32_t *const ctr = overflow + 1;
    __shared__ uint32_t s_u;
    for (;;) {
        uint32_t u = 0;
        if (bsz == 32u) {
            if (threadIdx.x == 0) u = atomicAdd(ctr, 1u);
            u = __shfl_sync(0xffffffffu, u, 0);
        } else {
            if (threadIdx.x == 0) s_u = atomicAdd(ctr, 1u);
            __syncthreads();
            u = s_u;
            __syncthreads();
        }
        uint64_t t0, t1;
        if (u < pin_blk) {
            t0 = u;
            t1 = (uint64_t)u + 1u;
        } else {
            t0 = (uint64_t)pin_blk + (uint64_t)(u - pin_blk) * chunk_blks;
            if (t0 >= nb_work) break;
            t1 = t0 + chunk_blks;
            if (t1 > nb_work) t1 = nb_work;
        }
        const uint64_t end64 = t1 * bsz;
        const uint32_t n_end = (end64 < n) ? (uint32_t)end64 : n;
        fill_walk_thread<RECBYTES, SLABBED, INDEX>(
            t0 * bsz + threadIdx.x, (uint64_t)bsz, plat, logp, n_end, xmax,
            logI, log_region, cursor, out, lay, overflow, walk_cur, walk_next,
            sieve_skip, j_base, gate, gate_shift,
            index, icap, ibase, index_ovf, skip57);
    }
}

'''

bk_anchor = "/* ---- --fill-rows: the smallest bucketed moduli, row by row ------------ *"
bk = rep(bk, bk_anchor, r54_kernels + bk_anchor, 1, "bench_kernels_anchor")

pc = rep(pc,
         "    uint32_t  nrow, nrow_fill;\n",
         "    uint32_t  nrow, nrow_fill, r54_pin;\n",
         1, "pside_r54_pin")

pc_init_anchor = "    SIDE_INIT_CK(cudaMemcpy(S->primes, fb->primes, (size_t)fb->n * 4,\n"
pc_init_add = """    {
        const char *pv = getenv("R54_PIN_P");
        const uint32_t pin_p = (pv && atoi(pv) >= 0) ? (uint32_t)atoi(pv) : 500000u;
        S->r54_pin = 0;
        while (S->r54_pin < fb->n && fb->primes[S->r54_pin] < pin_p) S->r54_pin++;
    }
"""
pc = rep(pc, pc_init_anchor, pc_init_add + pc_init_anchor, 1, "pipe_side_init_pin")

pc = rep(pc,
         "    SLAB_CK(cudaMemsetAsync(bk->overflow, 0, 4, st));\n",
         "    SLAB_CK(cudaMemsetAsync(bk->overflow, 0, 8, st));\n",
         1, "overflow_memset")

pc_launch_old = """            if (fb->n > nrow) {
                auto *const fill_kern = bk->index ? k_fill_atomic<4, SLABBED, true>
                                                  : k_fill_atomic<4, SLABBED, false>;
                fill_kern<<<fblocks, fthreads, 0, st>>>(
                    S->plat + nrow, S->logp + nrow, fb->n - nrow, xmax, cfg->logI,
                    log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                    SLABBED ? S->walk_cur + nrow : NULL,
                    SLABBED ? S->walk_next + nrow : NULL,
                    cfg->sieve_skip, j_base, gate, gshift,
                    bk->index, bk->icap, nrow, bk->index_ovf, skip57);
            }"""

pc_launch_new = """            if (fb->n > nrow) {
                static int r54_init = 0, r54_mode = 0, r54_logged[2] = {0, 0};
                static uint32_t r54_tile = 4u, r54_chunk = 8u;
                if (!r54_init) {
                    const char *m = getenv("R54_MODE");
                    if (m && !strcmp(m, "perm")) r54_mode = 1;
                    else if (m && !strcmp(m, "ctr")) r54_mode = 2;
                    const char *tv = getenv("R54_TILE");
                    if (tv && atoi(tv) > 0) r54_tile = (uint32_t)atoi(tv);
                    const char *cv = getenv("R54_CHUNK");
                    if (cv && atoi(cv) > 0) r54_chunk = (uint32_t)atoi(cv);
                    r54_init = 1;
                }
                const uint32_t nwork = fb->n - nrow;
                const uint32_t pin_n = (S->r54_pin > nrow) ? (S->r54_pin - nrow) : 0u;
                const uint32_t pin_blk = (uint32_t)(((uint64_t)pin_n + (uint32_t)fthreads - 1u) / (uint32_t)fthreads);
                if (r54_mode && !r54_logged[side & 1]) {
                    r54_logged[side & 1] = 1;
                    fprintf(stderr, "  r54: side %d mode=%s pin_entries=%u pin_blk=%u n=%u tile=%u chunk=%u fblocks=%d\\n",
                            side, r54_mode == 1 ? "perm" : "ctr", pin_n, pin_blk, nwork,
                            r54_tile, r54_chunk, fblocks);
                }
                if (r54_mode == 1) {
                    auto *const fk = bk->index ? k_fill_atomic_r54_perm<4, SLABBED, true>
                                               : k_fill_atomic_r54_perm<4, SLABBED, false>;
                    fk<<<fblocks, fthreads, 0, st>>>(
                        S->plat + nrow, S->logp + nrow, nwork, xmax, cfg->logI,
                        log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                        SLABBED ? S->walk_cur + nrow : NULL,
                        SLABBED ? S->walk_next + nrow : NULL,
                        cfg->sieve_skip, j_base, gate, gshift,
                        bk->index, bk->icap, nrow, bk->index_ovf, skip57,
                        pin_blk, r54_tile);
                } else if (r54_mode == 2) {
                    auto *const fk = bk->index ? k_fill_atomic_r54_ctr<4, SLABBED, true>
                                               : k_fill_atomic_r54_ctr<4, SLABBED, false>;
                    fk<<<fblocks, fthreads, 0, st>>>(
                        S->plat + nrow, S->logp + nrow, nwork, xmax, cfg->logI,
                        log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                        SLABBED ? S->walk_cur + nrow : NULL,
                        SLABBED ? S->walk_next + nrow : NULL,
                        cfg->sieve_skip, j_base, gate, gshift,
                        bk->index, bk->icap, nrow, bk->index_ovf, skip57,
                        pin_blk, r54_chunk);
                } else {
                    auto *const fill_kern = bk->index ? k_fill_atomic<4, SLABBED, true>
                                                      : k_fill_atomic<4, SLABBED, false>;
                    fill_kern<<<fblocks, fthreads, 0, st>>>(
                        S->plat + nrow, S->logp + nrow, nwork, xmax, cfg->logI,
                        log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                        SLABBED ? S->walk_cur + nrow : NULL,
                        SLABBED ? S->walk_next + nrow : NULL,
                        cfg->sieve_skip, j_base, gate, gshift,
                        bk->index, bk->icap, nrow, bk->index_ovf, skip57);
                }
            }"""
pc = rep(pc, pc_launch_old, pc_launch_new, 1, "fill_launch_dispatch")

pc = rep(pc, "PIPE_CK(cudaMalloc(&d_overflow, 4));", "PIPE_CK(cudaMalloc(&d_overflow, 8));", 1, "d_overflow")
pc = rep(pc, "PIPE_CK(cudaMalloc(&d_overflow_c, 4));", "PIPE_CK(cudaMalloc(&d_overflow_c, 8));", 1, "d_overflow_c")
pc = rep(pc, "if (e == cudaSuccess) e = cudaMalloc(&d_overflow_fa, 4);",
             "if (e == cudaSuccess) e = cudaMalloc(&d_overflow_fa, 8);", 2, "d_overflow_fa")

bk_p.write_text(bk)
pc_p.write_text(pc)
PYEOF
}

# Build REV's bench (and fbgen_gpu when $2 is "fb", or R54 patch when $2 is "r54")
# for this card; prints the directory holding the binaries. Cached in $W.
build() {
  local rev=$1 mode=${2:-} sha out wt rc targets="bench" phash=""
  [ "$mode" = fb ] && targets="bench fbgen_gpu"
  sha=$(git -C "$REPO" rev-parse --short=12 "$rev^{commit}") || return 1
  if [ "$mode" = r54 ]; then
    phash=$(r54_patch_py | sha256sum | cut -c1-8)
    out=$W/build.$sha.r54.$phash
  else
    out=$W/build.$sha
  fi
  if [ -x "$out/bench" ] && { [ "$mode" != fb ] || [ -x "$out/fbgen_gpu" ]; }; then
    echo "$out"; return 0
  fi
  wt=$W/wt.$sha.${mode:-plain}.$$
  git -C "$REPO" worktree add --detach "$wt" "$sha" >&2 || return 1
  rc=0
  if [ "$mode" = r54 ]; then
    r54_patch_py | python3 - "$wt" >&2 || rc=1
  fi
  if [ $rc -eq 0 ]; then
    make -C "$wt/bench" -j"$(nproc)" GPU_ARCH=native CF_LMAX=4 $targets >&2; rc=$?
  fi
  if [ $rc -eq 0 ]; then
    mkdir -p "$out" && for t in $targets; do cp -p "$wt/bench/$t" "$out/"; done || rc=1
  fi
  git -C "$REPO" worktree remove --force "$wt" >/dev/null 2>&1; rm -rf "$wt"
  git -C "$REPO" worktree prune >/dev/null 2>&1
  [ $rc -eq 0 ] && echo "$out"
}

echo "ab_r62: $(date '+%F %T') on $(hostname) (mode=$RUN_MODE)"
echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | head -1)"
if [ -n "$(git -C "$REPO" status --porcelain -- bench 2>/dev/null | grep -v 'ab_r62.sh')" ]; then
  echo "NOTE: bench/ has uncommitted changes; NEW/R54 are built from HEAD, not the working tree"
fi

# Auto-resolve BASE to the parent of the commit that introduced k_cofac_ecm, so
# checking in doc/script updates on top of Row 62 still works without -b.
if [ "$DO_R62" -eq 1 ] && [ -z "$OLDBIN" ] && [ -z "$BASE" ]; then
  BASE=$(git -C "$REPO" log -S 'k_cofac_ecm' --reverse --format='%P' -- bench/cofac.cuh 2>/dev/null | head -1 | awk '{print $1}')
  [ -n "$BASE" ] || BASE=HEAD~1
fi

if [ -z "$NEWBIN" ]; then
  d=$(build HEAD fb) || { echo "FAIL: building NEW (HEAD)"; exit 1; }
  NEWBIN=$d/bench; FBGEN=$d/fbgen_gpu
  NEWREV=$(git -C "$REPO" rev-parse --short HEAD)
else
  NEWREV="given"; FBGEN=$(dirname "$NEWBIN")/fbgen_gpu
fi
[ -x "$FBGEN" ] || { echo "FAIL: no fbgen_gpu next to NEW ($FBGEN)"; exit 1; }

OLDREV=""
if [ "$DO_R62" -eq 1 ]; then
  if [ -z "$OLDBIN" ]; then
    d=$(build "$BASE") || { echo "FAIL: building OLD ($BASE)"; exit 1; }
    OLDBIN=$d/bench; OLDREV=$(git -C "$REPO" rev-parse --short "$BASE")
  else
    OLDREV="given"
  fi
  # Row 62 = k_cofac_ecm (findings 173-174) with its lane groups (rlanes, 175).
  has_r62() { git -C "$REPO" grep -q 'k_cofac_ecm' "$1" -- bench/cofac.cuh &&
              git -C "$REPO" grep -q 'rlanes' "$1" -- bench/cofac.cuh; }
  if [ "$NEWREV" != given ] && ! has_r62 "$NEWREV"; then
    echo "REFUSE: NEW ($NEWREV) does not contain Row 62 (k_cofac_ecm with lane groups)."
    echo "  Commit Row 62 first, or pass -n NEW_BINARY."; exit 2
  fi
  if [ "$OLDREV" != given ] && git -C "$REPO" grep -q 'k_cofac_ecm' "$OLDREV" -- bench/cofac.cuh; then
    echo "REFUSE: OLD ($OLDREV) already contains k_cofac_ecm; pass -b with the commit before Row 62."; exit 2
  fi
  echo "OLD: $OLDBIN ($OLDREV, sha256 $(sha256sum "$OLDBIN" | cut -c1-8))"
fi
echo "NEW: $NEWBIN ($NEWREV, sha256 $(sha256sum "$NEWBIN" | cut -c1-8))"

R54BIN=""
if [ "$DO_R54" -eq 1 ]; then
  d=$(build HEAD r54) || { echo "FAIL: building R54 (HEAD + Row 54 patch)"; exit 1; }
  R54BIN=$d/bench
  echo "R54: $R54BIN ($(git -C "$REPO" rev-parse --short HEAD)+r54, sha256 $(sha256sum "$R54BIN" | cut -c1-8))"
  if command -v cuobjdump >/dev/null 2>&1; then
    echo "R54 resource check (slabbed k_fill_atomic<4,true,*>):"
    cuobjdump --dump-resource-usage "$R54BIN" 2>/dev/null |
      awk '/Function _Z.*k_fill_atomic.*ILi4ELb1E/ {f=$2; getline; printf "  %s -> %s\n", f, $0}'
  fi
fi
echo "rounds: $ROUNDS, --no-tuned, order alternating/rotated"

# Sets POLY, FB, ARGS for job $1; returns 1 if its files are missing.
job() {
  local mb=16
  case $1 in
    AS276) POLY=$REPO/oracle/AS276.job
           ARGS="--sq-side 1 --logI 16 --J 32768 --qrange 80000000: --nq 150" ;;
    c194)  POLY=$REPO/oracle/c194.job
           ARGS="--sq-side 1 --logI 16 --J 32768 --qrange 80000000: --nq 60" ;;
    c135)  POLY=$REPO/oracle/c135.job; mb=13
           ARGS="--sq-side 1 --logI 13 --region 13 --J 4096 --qrange 1500000:1510000" ;;
    de222b73)
           POLY=/tmp/ggnfs-client/files/de222b731c31184da38eb05f5eb8276c1789e16fa18e25b4cb1e00ed44fbd7f4
           FB=/tmp/ggnfs-client/files/de222b731c31184d.roots1.m16
           ARGS="--sq-side 0 --logI 16 --J 16384 --qrange 40000000:40003256"
           [ -f "$POLY" ] && [ -f "$FB" ]; return ;;
    *) echo "unknown job $1"; return 1 ;;
  esac
  [ -f "$POLY" ] || return 1
  FB=$W/fb.$1.m$mb
  if [ ! -s "$FB" ]; then
    echo "  generating the $1 factor base (maxbits $mb) ..."
    timeout -k 30 "$RUN_TIMEOUT" "$FBGEN" --poly "$POLY" --out "$FB" --maxbits $mb --device 0 > "$W/fbgen.$1.log" 2>&1 ||
      { echo "  FAIL: fbgen_gpu for $1 ($W/fbgen.$1.log)"; rm -f "$FB"; return 1; }
  fi
}

# run_r62 BIN JOB ARM ROUND: prints "wall rat alg"; relations -> $W/rel.JOB.ARM.
run_r62() {
  local rel=$W/rel.$2.$3 out=$W/out.$2.$3.$4 v
  rm -f "$rel" "$rel".part "$rel".part.ckpt "$rel".lock
  (cd "$W" && exec timeout -k 30 "$RUN_TIMEOUT" "$1" --pipeline --cofactor --no-tuned --device 0 \
       --poly "$POLY" --fb1 "$FB" $ARGS --relations "$rel") > "$out" 2>&1 || { echo "FAIL"; return 1; }
  v=$(awk '/wall clock per q, COMPLETE/ {w=$(NF-1)} /^  rational queue / {r=$3} /^  algebraic queue / {a=$3}
           END {print w, r, a}' "$out")
  echo "$v" | grep -qE '^[0-9.]+ [0-9.]+ [0-9.]+$' || { echo "FAIL (unparsed: $v)"; return 1; }
  echo "$v"
}

# run_r54 BIN JOB ARM ROUND FBLOCKS R54MODE: prints "wall fill apply sfa".
run_r54() {
  local bin=$1 j=$2 arm=$3 rnd=$4 fblk=$5 mode=$6
  local rel=$W/rel.r54.$j.$arm out=$W/out.r54.$j.$arm.$rnd v
  rm -f "$rel" "$rel".part "$rel".part.ckpt "$rel".lock
  (cd "$W" && R54_MODE="$mode" R54_TILE="$R54_TILE" R54_CHUNK="$R54_CHUNK" R54_PIN_P="$R54_PIN_P" \
       exec timeout -k 30 "$RUN_TIMEOUT" "$bin" --pipeline --cofactor --no-tuned --device 0 \
       --poly "$POLY" --fb1 "$FB" $ARGS --fill-blocks "$fblk" --relations "$rel") > "$out" 2>&1 || { echo "FAIL"; return 1; }
  if [ -n "$mode" ]; then
    grep -q "r54: side 1 mode=$mode " "$out" && grep -q "r54: side 0 mode=$mode " "$out" || {
      echo "FAIL (r54 mode=$mode did not dispatch on both sides)"; return 1; }
  fi
  v=$(awk 'BEGIN {s=0}
           /wall clock per q, COMPLETE/ {w=$(NF-1)}
           /^      fill / && $3 == "ms" {f=$2}
           /^      apply / && $3 == "ms" {a=$2}
           /^    side-1 fill ahead / && $5 == "ms" {s=$4}
           END {printf "%s %s %s %.3f\n", w, f, a, s}' "$out")
  echo "$v" | grep -qE '^[0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+$' || { echo "FAIL (unparsed: $v)"; return 1; }
  echo "$v"
}

median() { sort -g | awk '{v[NR]=$1} END {if (NR%2) print v[(NR+1)/2]; else print (v[NR/2]+v[NR/2+1])/2}'; }
pct() { awk -v o="$1" -v n="$2" 'BEGIN {printf "%+6.2f%%", (n/o-1)*100}'; }

GPUNAME=""
summary_r62=""
warmed_jobs=""

# ======================== PART 1: ROW 62 ====================================
if [ "$DO_R62" -eq 1 ]; then
  echo; echo "==================== PART 1: ROW 62 (k_cofac_ecm) ===================="
  for j in $JOBS; do
    echo; echo "=== R62: $j"
    job "$j" || { echo "  skipped: files not found"; continue; }
    run_r62 "$NEWBIN" "$j" warm 0 > /dev/null || { echo "  FAIL: warm-up run ($W/out.$j.warm.0)"; fail=$((fail+1)); continue; }
    warmed_jobs="$warmed_jobs $j "
    dl=$(grep -m1 -oE 'dev 0: [^,)]+' "$W/out.$j.warm.0"); [ -n "$dl" ] && GPUNAME=${dl#dev 0: }
    echo "  bench: ${dl:-no device line}"
    ident=0; ok_rounds=0; : > "$W/res.$j"
    for r in $(seq 1 "$ROUNDS"); do
      if [ $((r % 2)) -eq 1 ]; then order="OLD NEW"; else order="NEW OLD"; fi
      line="  r$r:"; v_old=""; v_new=""; rfail=0
      for a in $order; do
        case $a in OLD) b=$OLDBIN ;; NEW) b=$NEWBIN ;; esac
        v=$(run_r62 "$b" "$j" "$a" "$r") || { echo "  FAIL: $a round $r ($W/out.$j.$a.$r)"; fail=$((fail+1)); rfail=1; break; }
        case $a in OLD) v_old=$v ;; NEW) v_new=$v ;; esac
        set -- $v; line="$line $a wall $1 rat $2 alg $3 |"
      done
      [ "$rfail" -eq 0 ] || continue
      echo "OLD $v_old" >> "$W/res.$j"
      echo "NEW $v_new" >> "$W/res.$j"
      ok_rounds=$((ok_rounds+1))
      if cmp -s "$W/rel.$j.OLD" "$W/rel.$j.NEW"; then ident=$((ident+1)); rc="relations identical"
      else rc="RELATIONS DIFFER"; fail=$((fail+1)); fi
      echo "$line $rc ($(wc -l < "$W/rel.$j.NEW") relations)"
    done
    [ "$ok_rounds" -gt 0 ] || { echo "==> $j: NO COMPLETED ROUNDS"; continue; }
    med() { awk -v a="$1" -v k="$2" '$1==a {print $k}' "$W/res.$j" | median; }
    wo=$(med OLD 2); wn=$(med NEW 2)
    s=$(printf '%-9s wall %7.2f -> %7.2f ms/q (%s) | rat %5.2f -> %5.2f | alg %5.2f -> %5.2f | relations identical %d/%d' \
        "$j" "$wo" "$wn" "$(pct "$wo" "$wn")" \
        "$(med OLD 3)" "$(med NEW 3)" "$(med OLD 4)" "$(med NEW 4)" "$ident" "$ok_rounds")
    echo "==> $s"; summary_r62="$summary_r62$s"$'\n'
  done
fi

# ======================== PART 2: ROW 54 ====================================
summary_r54=""
r54_prof_job=""
if [ "$DO_R54" -eq 1 ]; then
  echo; echo "==================== PART 2: ROW 54 (fill prime order + counter grid) ===================="
  echo "config: R54_TILE=$R54_TILE blks ($((R54_TILE*32)) primes/tile), R54_CHUNK=$R54_CHUNK blks ($((R54_CHUNK*32)) primes/atomic), pin p < $R54_PIN_P"
  r54_arms=(g4608 g589824 perm ctr)
  for j in $R54_JOBS; do
    echo; echo "=== R54: $j"
    job "$j" || { echo "  skipped: files not found"; continue; }
    [ -n "$r54_prof_job" ] || r54_prof_job="$j"
    case "$warmed_jobs" in
      *" $j "*) ;;
      *) run_r54 "$NEWBIN" "$j" warm 0 589824 "" > /dev/null || { echo "  FAIL: R54 warm-up ($W/out.r54.$j.warm.0)"; fail=$((fail+1)); continue; }
         dl=$(grep -m1 -oE 'dev 0: [^,)]+' "$W/out.r54.$j.warm.0"); [ -n "$dl" ] && GPUNAME=${dl#dev 0: }
         echo "  bench: ${dl:-no device line}" ;;
    esac
    : > "$W/res.r54.$j"
    ok_rounds=0; id_4608=0; id_perm=0; id_ctr=0; logged_pin=0
    for r in $(seq 1 "$ROUNDS"); do
      off=$(( (r - 1) % 4 ))
      line="  r$r:"; rfail=0
      v_g4608=""; v_g589824=""; v_perm=""; v_ctr=""
      for i in 0 1 2 3; do
        a=${r54_arms[$(( (i + off) % 4 ))]}
        case $a in
          g4608)   b=$NEWBIN; fb=4608;   m="" ;;
          g589824) b=$NEWBIN; fb=589824; m="" ;;
          perm)    b=$R54BIN; fb=589824; m="perm" ;;
          ctr)     b=$R54BIN; fb=4608;   m="ctr" ;;
        esac
        v=$(run_r54 "$b" "$j" "$a" "$r" "$fb" "$m") || { echo "  FAIL: R54 $a round $r ($W/out.r54.$j.$a.$r)"; fail=$((fail+1)); rfail=1; break; }
        case $a in
          g4608)   v_g4608=$v ;;
          g589824) v_g589824=$v ;;
          perm)    v_perm=$v ;;
          ctr)     v_ctr=$v ;;
        esac
        set -- $v
        if [ "$4" != "0.000" ]; then line="$line $a w=$1 f=$2+$4 a=$3 |"
        else line="$line $a w=$1 f=$2 a=$3 |"; fi
      done
      [ "$rfail" -eq 0 ] || continue
      if [ "$logged_pin" -eq 0 ]; then
        grep -h -E '^  r54: ' "$W/out.r54.$j.perm.$r" "$W/out.r54.$j.ctr.$r"
        logged_pin=1
      fi
      printf 'g4608 %s\ng589824 %s\nperm %s\nctr %s\n' "$v_g4608" "$v_g589824" "$v_perm" "$v_ctr" >> "$W/res.r54.$j"
      ok_rounds=$((ok_rounds+1))
      rc="rels identical"
      if cmp -s "$W/rel.r54.$j.g589824" "$W/rel.r54.$j.g4608"; then id_4608=$((id_4608+1)); else rc="DIFF(g4608)"; fail=$((fail+1)); fi
      if cmp -s "$W/rel.r54.$j.g589824" "$W/rel.r54.$j.perm";  then id_perm=$((id_perm+1)); else rc="DIFF(perm)";  fail=$((fail+1)); fi
      if cmp -s "$W/rel.r54.$j.g589824" "$W/rel.r54.$j.ctr";   then id_ctr=$((id_ctr+1));   else rc="DIFF(ctr)";   fail=$((fail+1)); fi
      echo "$line $rc ($(wc -l < "$W/rel.r54.$j.g589824") rels)"
    done
    [ "$ok_rounds" -gt 0 ] || { echo "==> R54 $j: NO COMPLETED ROUNDS"; continue; }
    med54() { awk -v a="$1" -v k="$2" '$1==a {print $k}' "$W/res.r54.$j" | median; }
    w4=$(med54 g4608 2);   f4=$(med54 g4608 3);   a4=$(med54 g4608 4);   s4=$(med54 g4608 5)
    w5=$(med54 g589824 2); f5=$(med54 g589824 3); a5=$(med54 g589824 4); s5=$(med54 g589824 5)
    wp=$(med54 perm 2);    fp=$(med54 perm 3);    ap=$(med54 perm 4);    sp=$(med54 perm 5)
    wc=$(med54 ctr 2);     fc=$(med54 ctr 3);     ac=$(med54 ctr 4);     sc=$(med54 ctr 5)
    sfa_note=""
    [ "$s4" != "0.000" ] && sfa_note=" (note: --slab-fill-ahead active: sfa=$s4/$s5/$sp/$sc ms/q)"
    blk=$(printf '%-8s g4608   wall %7.2f ms/q               | fill %6.2f ms/q               | apply %6.2f | rels %d/%d\n' \
            "$j" "$w4" "$f4" "$a4" "$id_4608" "$ok_rounds"
          printf '%-8s g589824 wall %7.2f (%s vs 4608) | fill %6.2f (%s vs 4608) | apply %6.2f | ref\n' \
            "$j" "$w5" "$(pct "$w4" "$w5")" "$f5" "$(pct "$f4" "$f5")" "$a5"
          printf '%-8s perm    wall %7.2f (%s vs 4608, %s vs 589824) | fill %6.2f (%s, %s) | apply %6.2f | rels %d/%d\n' \
            "$j" "$wp" "$(pct "$w4" "$wp")" "$(pct "$w5" "$wp")" "$fp" "$(pct "$f4" "$fp")" "$(pct "$f5" "$fp")" "$ap" "$id_perm" "$ok_rounds"
          printf '%-8s ctr     wall %7.2f (%s vs 4608, %s vs 589824) | fill %6.2f (%s, %s) | apply %6.2f | rels %d/%d' \
            "$j" "$wc" "$(pct "$w4" "$wc")" "$(pct "$w5" "$wc")" "$fc" "$(pct "$f4" "$fc")" "$(pct "$f5" "$fc")" "$ac" "$id_ctr" "$ok_rounds")
    [ -n "$sfa_note" ] && echo "  $sfa_note"
    printf '%s\n' "$blk" | sed 's/^/==> /'
    summary_r54="$summary_r54$blk"$'\n'
  done

  # Optional quick nsys (3 q, kernel tail/duration) + ncu (1 q, L2 hit rate) on
  # the first Row 54 job. Non-fatal if tools are absent or lack container perms.
  if [ "$SKIP_PROF" != "1" ] && [ -n "$r54_prof_job" ] && job "$r54_prof_job"; then
    echo; echo "=== R54 diagnostics ($r54_prof_job, optional, non-fatal)"
    if command -v nsys >/dev/null 2>&1 && nsys --version >/dev/null 2>&1; then
      echo "--- nsys (3 q, no --cofactor): k_fill_atomic* duration stats ---"
      for a in g4608 g589824 perm ctr; do
        case $a in
          g4608)   b=$NEWBIN; fb=4608;   m="" ;;
          g589824) b=$NEWBIN; fb=589824; m="" ;;
          perm)    b=$R54BIN; fb=589824; m="perm" ;;
          ctr)     b=$R54BIN; fb=4608;   m="ctr" ;;
        esac
        rep=$W/nsys.r54.$r54_prof_job.$a
        rm -f "$rep.nsys-rep" "$rep.sqlite"
        if (cd "$W" && R54_MODE="$m" R54_TILE="$R54_TILE" R54_CHUNK="$R54_CHUNK" R54_PIN_P="$R54_PIN_P" \
            timeout -k 10 180 nsys profile --trace=cuda --sample=none --cpuctxsw=none -f true -o "$rep" \
            "$b" --pipeline --no-tuned --device 0 --poly "$POLY" --fb1 "$FB" $ARGS --nq 3 --fill-blocks "$fb") \
            > "$W/nsys.r54.$a.log" 2>&1; then
          echo "  [$a]"
          st=$(nsys stats --report cuda_gpu_kern_sum "$rep.nsys-rep" 2>/dev/null ||
               nsys stats --report gpukernsum "$rep.nsys-rep" 2>/dev/null || true)
          printf '%s\n' "$st" | grep -E 'Time ?\(%\)|k_fill_atomic' | sed 's/^/    /'
        else
          echo "  [$a] nsys failed (skipped; see $W/nsys.r54.$a.log)"
        fi
      done
    else
      echo "  nsys: not installed/usable on this host (skipped)"
    fi

    if command -v ncu >/dev/null 2>&1 && ncu --version >/dev/null 2>&1; then
      echo "--- ncu (1 q, first 4 k_fill_atomic* launches): L2 hit rate & sectors ---"
      ncu_denied=0
      for a in g4608 g589824 perm ctr; do
        [ "$ncu_denied" -eq 0 ] || break
        case $a in
          g4608)   b=$NEWBIN; fb=4608;   m="" ;;
          g589824) b=$NEWBIN; fb=589824; m="" ;;
          perm)    b=$R54BIN; fb=589824; m="perm" ;;
          ctr)     b=$R54BIN; fb=4608;   m="ctr" ;;
        esac
        out_ncu=$W/ncu.r54.$r54_prof_job.$a.csv
        if (cd "$W" && R54_MODE="$m" R54_TILE="$R54_TILE" R54_CHUNK="$R54_CHUNK" R54_PIN_P="$R54_PIN_P" \
            timeout -k 10 180 ncu --csv --launch-skip 0 --launch-count 4 -k regex:k_fill_atomic \
            --metrics lts__t_sector_hit_rate.pct,lts__t_sectors.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__t_sectors_op_atom.sum,gpu__time_duration.sum \
            "$b" --pipeline --no-tuned --device 0 --poly "$POLY" --fb1 "$FB" $ARGS --nq 1 --fill-blocks "$fb") \
            > "$out_ncu" 2>&1; then
          if grep -q 'ERR_NVGPUCTRPERM' "$out_ncu"; then
            echo "  ncu: no GPU perf-counter permission (ERR_NVGPUCTRPERM; skipped)"
            ncu_denied=1
          else
            echo "  [$a]"
            python3 - "$out_ncu" <<'PYNCU'
import csv, sys
rows = []
with open(sys.argv[1]) as f:
    for line in f:
        if line.startswith('"ID"'):
            rows = list(csv.DictReader([line] + f.readlines()))
            break
by_id = {}
for r in rows:
    k = (r.get("ID",""), r.get("Kernel Name","")[:42])
    by_id.setdefault(k, {})[r.get("Metric Name","")] = f"{r.get('Metric Value','')} {r.get('Metric Unit','')}".strip()
for (i, kn), m in sorted(by_id.items(), key=lambda x: int(x[0][0]) if x[0][0].isdigit() else 0):
    print(f"    #{i} {kn}: dur={m.get('gpu__time_duration.sum','?')} | L2hit={m.get('lts__t_sector_hit_rate.pct','?')} | sec={m.get('lts__t_sectors.sum','?')} (r={m.get('lts__t_sectors_op_read.sum','?')}, w={m.get('lts__t_sectors_op_write.sum','?')}, a={m.get('lts__t_sectors_op_atom.sum','?')})")
PYNCU
          fi
        else
          if grep -q 'ERR_NVGPUCTRPERM' "$out_ncu"; then
            echo "  ncu: no GPU perf-counter permission (ERR_NVGPUCTRPERM; skipped)"
            ncu_denied=1
          else
            echo "  [$a] ncu failed (skipped; see $out_ncu)"
          fi
        fi
      done
    else
      echo "  ncu: not installed/usable on this host (skipped)"
    fi
  fi
fi

echo
gpu_lbl=${GPUNAME:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}
if [ -n "$summary_r62" ]; then
  echo "=== SUMMARY ROW 62 ($gpu_lbl; medians of $ROUNDS rounds; OLD $OLDREV -> NEW $NEWREV)"
  printf '%s' "$summary_r62"
fi
if [ -n "$summary_r54" ]; then
  echo "=== SUMMARY ROW 54 ($gpu_lbl; medians of $ROUNDS rounds; tile=$R54_TILE blks, chunk=$R54_CHUNK blks, pin p<$R54_PIN_P)"
  printf '%s' "$summary_r54"
fi
echo "ab_r62: $fail failed; log $LOG"
[ "$fail" -eq 0 ]
