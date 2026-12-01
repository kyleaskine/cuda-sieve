#!/usr/bin/env bash
# ab_r62.sh -- TEMPORARY cross-card A/B for STATUS row 62 (findings 172-175):
# k_cofac_ecm, the warp-converged ECM kernel with record refill and
# late-round lane groups, against the commit before it, on an Ada or Ampere
# card. Delete this file once its results are in RESULTS.md.
#
# Builds both arms for THIS card (GPU_ARCH=native) in throwaway git worktrees
# under $AB_DIR (default work/ab_r62 in the repo: gitignored, and unlike /tmp
# it survives a WSL restart; builds are cached there by commit), so the
# checkout's bench/bench -- the binary a client runs -- is never touched:
#   OLD  -b REV (default HEAD~1, the commit before Row 62), or -o BINARY
#   NEW  HEAD, or -n BINARY
# Built from revisions, NEW must contain Row 62 and OLD must not (checked by
# k_cofac_ecm and its lane groups in bench/cofac.cuh); otherwise it refuses,
# so commit Row 62 first, or point -b/-n at the right pair.
# Then runs every job ROUNDS times per arm (default 4), interleaved, order
# alternating, after one discarded warm-up, with --no-tuned, and prints per
# round and per job (medians): wall clock per q, the rational and algebraic
# ECM queues (ms per q), and whether the two arms' relation files are
# byte-identical. They must be, every round: Row 62 changes no relation.
#
# Jobs, each run if its files exist (-j "AS276 c135" picks some):
#   AS276     oracle/AS276.job, I16 3LP algebraic, 150 q   (Row 62 gains here)
#   c194      oracle/c194.job,  I16 3LP algebraic,  60 q   (and here)
#   de222b73  the NFS@Home client's cached job and factor base, if present:
#             /tmp/ggnfs-client/files/de222b731c31184d...   (and here)
#   c135      oracle/c135.job,  I13 2LP              (Row 62 about neutral)
# Factor bases are generated once per job with NEW's fbgen_gpu into $AB_DIR.
#
# Usage: bash bench/ab_r62.sh [-r ROUNDS] [-b BASE_REV] [-o OLD_BIN] [-n NEW_BIN] [-j "JOBS"]
# Refuses with a CUDA NFS@Home client running (FORCE=1 overrides) and warns
# if nvidia-smi lists another compute process (it cannot see Windows ones
# under WSL). CUDA_DEVICE_ORDER=PCI_BUS_ID, so device 0 is nvidia-smi's first
# card, and the card named is the one bench reports. Each run is killed after
# RUN_TIMEOUT seconds (default 1800) and counted as failed. Everything printed
# also goes to $AB_DIR/ab_r62.<host>.<time>.log. Exits nonzero on a failed
# build or run, an unparsable result, or any relation difference.
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd) || exit 1
ROUNDS=4; BASE=HEAD~1; OLDBIN=; NEWBIN=; JOBS="AS276 c194 de222b73 c135"
while getopts r:b:o:n:j:h opt; do
  case $opt in
    r) ROUNDS=$OPTARG ;; b) BASE=$OPTARG ;; o) OLDBIN=$OPTARG ;;
    n) NEWBIN=$OPTARG ;; j) JOBS=$OPTARG ;; *) sed -n '2,39p' "$0"; exit 2 ;;
  esac
done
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

# Build REV's bench (and fbgen_gpu when $2 is "fb") for this card; prints the
# directory holding the binaries. Cached by commit in $W/build.<sha>.
build() {
  local rev=$1 sha out wt rc targets="bench"
  [ "${2:-}" = fb ] && targets="bench fbgen_gpu"
  sha=$(git -C "$REPO" rev-parse --short=12 "$rev^{commit}") || return 1
  out=$W/build.$sha
  if [ -x "$out/bench" ] && { [ "${2:-}" != fb ] || [ -x "$out/fbgen_gpu" ]; }; then
    echo "$out"; return 0
  fi
  wt=$W/wt.$sha.$$
  git -C "$REPO" worktree add --detach "$wt" "$sha" >&2 || return 1
  make -C "$wt/bench" -j"$(nproc)" GPU_ARCH=native CF_LMAX=4 $targets >&2; rc=$?
  if [ $rc -eq 0 ]; then
    mkdir -p "$out" && for t in $targets; do cp -p "$wt/bench/$t" "$out/"; done || rc=1
  fi
  git -C "$REPO" worktree remove --force "$wt" >/dev/null 2>&1; rm -rf "$wt"
  git -C "$REPO" worktree prune >/dev/null 2>&1
  [ $rc -eq 0 ] && echo "$out"
}

echo "ab_r62: $(date '+%F %T') on $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | head -1)"
if [ -n "$(git -C "$REPO" status --porcelain -- bench 2>/dev/null | grep -v 'ab_r62.sh')" ]; then
  echo "NOTE: bench/ has uncommitted changes; NEW is built from HEAD, not the working tree"
fi
if [ -z "$NEWBIN" ]; then
  d=$(build HEAD fb) || { echo "FAIL: building NEW (HEAD)"; exit 1; }
  NEWBIN=$d/bench; FBGEN=$d/fbgen_gpu
  NEWREV=$(git -C "$REPO" rev-parse --short HEAD)
else
  NEWREV="given"; FBGEN=$(dirname "$NEWBIN")/fbgen_gpu
fi
if [ -z "$OLDBIN" ]; then
  d=$(build "$BASE") || { echo "FAIL: building OLD ($BASE)"; exit 1; }
  OLDBIN=$d/bench; OLDREV=$(git -C "$REPO" rev-parse --short "$BASE")
else
  OLDREV="given"
fi
[ -x "$FBGEN" ] || { echo "FAIL: no fbgen_gpu next to NEW ($FBGEN)"; exit 1; }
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
echo "NEW: $NEWBIN ($NEWREV, sha256 $(sha256sum "$NEWBIN" | cut -c1-8))"
echo "rounds: $ROUNDS, --no-tuned, order alternating; queues are ms per q"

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

# run BIN JOB ARM ROUND: prints "wall rat alg"; the relations go to
# $W/rel.JOB.ARM. Fails on a nonzero exit, the timeout, or a result without
# all three numbers (a missing line would otherwise shift the columns).
run() {
  local rel=$W/rel.$2.$3 out=$W/out.$2.$3.$4 v
  rm -f "$rel" "$rel".part "$rel".part.ckpt "$rel".lock
  (cd "$W" && exec timeout -k 30 "$RUN_TIMEOUT" "$1" --pipeline --cofactor --no-tuned --device 0 \
       --poly "$POLY" --fb1 "$FB" $ARGS --relations "$rel") > "$out" 2>&1 || { echo "FAIL"; return 1; }
  v=$(awk '/wall clock per q, COMPLETE/ {w=$(NF-1)} /^  rational queue / {r=$3} /^  algebraic queue / {a=$3}
           END {print w, r, a}' "$out")
  echo "$v" | grep -qE '^[0-9.]+ [0-9.]+ [0-9.]+$' || { echo "FAIL (unparsed: $v)"; return 1; }
  echo "$v"
}
median() { sort -g | awk '{v[NR]=$1} END {if (NR%2) print v[(NR+1)/2]; else print (v[NR/2]+v[NR/2+1])/2}'; }

summary=""
for j in $JOBS; do
  echo; echo "=== $j"
  job "$j" || { echo "  skipped: files not found"; continue; }
  run "$NEWBIN" "$j" warm 0 > /dev/null || { echo "  FAIL: warm-up run ($W/out.$j.warm.0)"; fail=$((fail+1)); continue; }
  dl=$(grep -m1 -oE 'dev 0: [^,)]+' "$W/out.$j.warm.0"); [ -n "$dl" ] && GPUNAME=${dl#dev 0: }
  echo "  bench: ${dl:-no device line}" 
  ident=0; : > "$W/res.$j"
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="OLD NEW"; else order="NEW OLD"; fi
    line="  r$r:"
    for a in $order; do
      case $a in OLD) b=$OLDBIN ;; NEW) b=$NEWBIN ;; esac
      v=$(run "$b" "$j" "$a" "$r") || { echo "  FAIL: $a round $r ($W/out.$j.$a.$r)"; fail=$((fail+1)); continue 2; }
      echo "$a $v" >> "$W/res.$j"
      set -- $v; line="$line $a wall $1 rat $2 alg $3 |"
    done
    if cmp -s "$W/rel.$j.OLD" "$W/rel.$j.NEW"; then ident=$((ident+1)); rc="relations identical"
    else rc="RELATIONS DIFFER"; fail=$((fail+1)); fi
    echo "$line $rc ($(wc -l < "$W/rel.$j.NEW") relations)"
  done
  med() { awk -v a="$1" -v k="$2" '$1==a {print $k}' "$W/res.$j" | median; }
  wo=$(med OLD 2); wn=$(med NEW 2)
  s=$(printf '%-9s wall %7.2f -> %7.2f ms/q (%+6.2f%%) | rat %5.2f -> %5.2f | alg %5.2f -> %5.2f | relations identical %d/%d' \
      "$j" "$wo" "$wn" "$(awk -v o="$wo" -v n="$wn" 'BEGIN {print (n/o-1)*100}')" \
      "$(med OLD 3)" "$(med NEW 3)" "$(med OLD 4)" "$(med NEW 4)" "$ident" "$ROUNDS")
  echo "==> $s"; summary="$summary$s"$'\n'
done

echo; echo "=== SUMMARY (${GPUNAME:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}; medians of $ROUNDS rounds; OLD $OLDREV -> NEW $NEWREV)"
printf '%s' "$summary"
echo "ab_r62: $fail failed; log $LOG"
[ "$fail" -eq 0 ]
