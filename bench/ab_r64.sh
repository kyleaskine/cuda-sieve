#!/usr/bin/env bash
# ab_r64.sh -- TEMPORARY cross-card A/B for STATUS row 64 (finding 179) on
# Ampere (sm_86) and Ada (sm_89). Delete it once its results are in RESULTS.md.
#
# Why: row 64 made k_fill_s0_dyn side 0's fill on every card under
# --pipeline. It runs its own one-wave grid (SMs x 8 blocks of 128 threads)
# and ignores --fill-blocks, so on sm_86/sm_89 at logI 16 side 0 no longer
# gets those cards' built-in 589824 grid (TUNED_CARD_FILL_BLOCKS: -22 to -24%
# wall on the 3060, findings 161 and 178). Finding 179: the 4070 SUPER gained
# on every job (section 6); the 3060 gained 4.37% on de222b73 but lost 0.90%
# on c194 and AS276, with the apply up on all three (section 7). Section 8:
# uint2 records are worth 4-12% there and k_fill_s0_dyn without them loses to
# k_fill_atomic at 589824, so ATOMU2 (STATUS row 71) gives k_fill_atomic the
# uint2 records too. Finding 186: ATOMU2 won on the 3060 by 3.9-8.1%, so sm_86
# at logI 16 now defaults to it; NEW therefore forces k_fill_s0_dyn on.
#
# Builds the arms for THIS card (GPU_ARCH=native) in throwaway git worktrees
# under $AB_DIR (default work/ab_r64 in the repo; cached by commit), so
# bench/bench is never touched. All arms run --no-tuned: the card's built-in
# defaults apply, saved tuning does not. Every arm's relations must be
# byte-identical to NEW's.
#   OLD    the commit before row 64 (auto: parent of the commit that
#          introduced k_fill_s0_dyn, cec862e), or -b REV, or -o BINARY.
#          -b 27f433a (finding 178's NEW) also folds in rows 63 and 50 part 2.
#   NEW    HEAD, or -n BINARY, with --fill-s0-dyn: k_fill_s0_dyn even where
#          the card's default is k_fill_atomic (sm_86 at logI 16, finding 186),
#          so every arm below is still measured against it there (NOU2
#          and G3 carry --fill-s0-dyn too)
#   NODYN  NEW --no-fill-s0-dyn (and --no-fill-u2 where NEW knows it): side 0
#          back on k_fill_atomic at this card's grid, with separate record and
#          index arrays, as before row 64. Run only on jobs where NEW runs
#          k_fill_s0_dyn.
#   ATOMU2 NEW --no-fill-s0-dyn alone, on a NEW whose k_fill_atomic has the
#          uint2 form (row 71): the card's grid with uint2 records. Run only
#          where NEW runs k_fill_s0_dyn with uint2 records.
#   NOU2   NEW --no-fill-u2: k_fill_s0_dyn with separate record and index
#          arrays. Run only where NEW runs k_fill_s0_dyn with uint2 records
#          (free VRAM decides) and NEW knows --no-fill-u2.
#   G3     NEW --fill-gate-shift 3: row 64's shift-2 gate undone. Run only
#          where NEW takes shift 2 as this card's default (>= 48 MB L2: the
#          4080 SUPER yes, the 3060 no).
#   NEW vs NODYN is row 64's question. NOU2 vs NODYN is the dyn grid alone,
#   NEW vs NOU2 the uint2 records alone, NEW vs ATOMU2 row 71's question.
#   OLD vs NEW is everything since row 64 with k_fill_s0_dyn forced. On sm_86
#   at logI 16 the binary's own default is ATOMU2, so where OLD and ATOMU2
#   both ran the summary also prints ATOMU2 vs OLD.
#
# Jobs (-j, default "de222b73 c194 AS276 c135"):
#   de222b73  /tmp/ggnfs-client/files/de222b73... (skipped if absent),
#             I16 special-q on side 0, the case row 64 helped most
#   c194      oracle/c194.job,  I16, 60 q
#   AS276     oracle/AS276.job, I16, 150 q
#   c135      oracle/c135.job,  I13 one slab: k_fill_s0_dyn never runs there,
#             so OLD vs NEW only (rows 65 onward on a small job)
# -u, the uint2 follow-up: no OLD arm, jobs default to "de222b73 c194 AS276",
#   and NEW must know --no-fill-u2 (commit it first: NEW is built from HEAD).
# Arm order rotates every round. Roughly 1 to 1.5 h on a 3060 with the
# default 4 rounds, plus two builds; a third of that on a 4080 SUPER.
#
# Usage: bash bench/ab_r64.sh [-u] [-r ROUNDS] [-b BASE_REV] [-o OLD_BIN]
#                             [-n NEW_BIN] [-j "JOBS"]
# Env: AB_DIR, RUN_TIMEOUT (1800 s per run), FORCE=1, SKIP_PROF=1 (no nsys).
# nsys: from PATH, else /usr/local/cuda/bin or /opt/nvidia/nsight-systems/*/bin;
# optional (rental containers often block it). Every arm runs --verbose-q, and
# the "s0 fill" column is side 0's own fill per q (event-timed, band median).
# Refuses with a CUDA NFS@Home client running (FORCE=1 overrides).
# CUDA_DEVICE_ORDER=PCI_BUS_ID. Everything printed also goes to
# $AB_DIR/ab_r64.<host>.<time>.log. Exits nonzero on any failed build or run,
# unparsable result, arm that did not run what it claims, or relation
# mismatch (a missing or failing nsys is not counted).
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd) || exit 1
ROUNDS=4; BASE=; OLDBIN=; NEWBIN=; U2RUN=0
JOBS=
while getopts ur:b:o:n:j:h opt; do
  case $opt in
    u) U2RUN=1 ;;
    r) ROUNDS=$OPTARG ;; b) BASE=$OPTARG ;; o) OLDBIN=$OPTARG ;;
    n) NEWBIN=$OPTARG ;; j) JOBS=$OPTARG ;;
    *) sed -n '2,70p' "$0"; exit 2 ;;
  esac
done
if [ -z "$JOBS" ]; then
  if [ "$U2RUN" -eq 1 ]; then JOBS="de222b73 c194 AS276"; else JOBS="de222b73 c194 AS276 c135"; fi
fi
if [ "$U2RUN" -eq 1 ] && { [ -n "$BASE" ] || [ -n "$OLDBIN" ]; }; then
  echo "bad: -u runs no OLD arm, so -b and -o do not apply"; exit 2
fi
case $ROUNDS in ''|*[!0-9]*|0) echo "bad -r: $ROUNDS (want a positive integer)"; exit 2 ;; esac
SKIP_PROF=${SKIP_PROF:-0}

W=${AB_DIR:-$REPO/work/ab_r64}; mkdir -p "$W" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
W=$(cd "$W" && pwd)       # runs cd into $W: every path must be absolute
for v in OLDBIN NEWBIN; do
  if [ -n "${!v}" ]; then
    [ -x "${!v}" ] || { echo "not an executable: ${!v}"; exit 2; }
    printf -v "$v" '%s' "$(cd "$(dirname "${!v}")" && pwd)/$(basename "${!v}")"
  fi
done
LOG=$W/ab_r64.$(hostname).$(date +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
fail=0

cuda_client() { ps -eo args | grep -v grep | grep -E 'ggnfs-sieve-client|run-cuda-client' |
                grep -qE 'run-cuda-client|engine=cuda|cuda-bench'; }
if cuda_client && [ -z "${FORCE:-}" ]; then
  echo "REFUSE: an NFS@Home CUDA client is running; stop it first (or FORCE=1)"; exit 2
fi
others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
[ -n "$others" ] && echo "WARNING: other compute processes on the card: $others"
NSYS=$(command -v nsys 2>/dev/null ||
       ls -1 /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | tail -1)
if [ "$SKIP_PROF" != 1 ] && { [ -z "$NSYS" ] || ! "$NSYS" --version >/dev/null 2>&1; }; then
  echo "NOTE: no usable nsys (not installed, or blocked in this container), so the profile"
  echo "      step is skipped. The summary's 's0 fill' column (side 0's fill, from --verbose-q)"
  echo "      still gives the key number; SKIP_PROF=1 silences this."
  NSYS=
fi

# Build REV's bench (and fbgen_gpu when $2 is "fb") for this card; prints the
# directory holding the binaries. Cached in $W by commit.
build() {
  local rev=$1 mode=${2:-} sha out wt rc targets="bench"
  [ "$mode" = fb ] && targets="bench fbgen_gpu"
  sha=$(git -C "$REPO" rev-parse --short=12 "$rev^{commit}") || return 1
  out=$W/build.$sha
  if [ -x "$out/bench" ] && { [ "$mode" != fb ] || [ -x "$out/fbgen_gpu" ]; }; then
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

echo "ab_r64: $(date '+%F %T') on $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | head -1)"
if [ -n "$(git -C "$REPO" status --porcelain -- bench 2>/dev/null | grep -v 'ab_r64.sh')" ]; then
  echo "NOTE: bench/ has uncommitted changes; NEW is built from HEAD, not the working tree"
fi

has_dyn() { git -C "$REPO" grep -q 'k_fill_s0_dyn' "$1" -- bench/pipeline.cuh; }
if [ "$U2RUN" -eq 0 ] && [ -z "$OLDBIN" ] && [ -z "$BASE" ]; then
  BASE=$(git -C "$REPO" log -S 'k_fill_s0_dyn' --reverse --format='%P' -- bench/pipeline.cuh 2>/dev/null |
         head -1 | awk '{print $1}')
  [ -n "$BASE" ] || { echo "REFUSE: cannot find the commit that introduced k_fill_s0_dyn; pass -b or -o"; exit 2; }
fi

if [ -z "$NEWBIN" ]; then
  NEWREV=$(git -C "$REPO" rev-parse --short HEAD)
  has_dyn "$NEWREV" || { echo "REFUSE: NEW (HEAD $NEWREV) does not contain row 64 (k_fill_s0_dyn); pass -n NEW_BINARY"; exit 2; }
  d=$(build HEAD fb) || { echo "FAIL: building NEW (HEAD)"; exit 1; }
  NEWBIN=$d/bench; FBGEN=$d/fbgen_gpu
else
  NEWREV="given"; FBGEN=$(dirname "$NEWBIN")/fbgen_gpu
fi
[ -x "$FBGEN" ] || { echo "FAIL: no fbgen_gpu next to NEW ($FBGEN)"; exit 1; }
# Does NEW know --no-fill-u2? (bench --help may exit nonzero.)
HAS_NOU2=0; HAS_ATOMU2=0
NEWHELP=$("$NEWBIN" --help 2>&1 || true)
grep -q -- '--no-fill-u2' <<< "$NEWHELP" && HAS_NOU2=1
grep -q 'under k_fill_s0_dyn or k_fill_atomic' <<< "$NEWHELP" && HAS_ATOMU2=1
if [ "$U2RUN" -eq 1 ] && [ "$HAS_NOU2" -eq 0 ]; then
  echo "REFUSE: -u needs a NEW that knows --no-fill-u2 ($NEWBIN, $NEWREV); commit it or pass -n"; exit 2
fi

if [ "$U2RUN" -eq 1 ]; then
  OLDREV="none (-u)"
elif [ -z "$OLDBIN" ]; then
  OLDREV=$(git -C "$REPO" rev-parse --short "$BASE^{commit}") || { echo "REFUSE: bad -b $BASE"; exit 2; }
  if has_dyn "$OLDREV"; then
    echo "REFUSE: OLD ($OLDREV) already contains k_fill_s0_dyn; pass -b with a commit before row 64"; exit 2
  fi
  d=$(build "$OLDREV") || { echo "FAIL: building OLD ($OLDREV)"; exit 1; }
  OLDBIN=$d/bench
else
  OLDREV="given"
fi
[ "$U2RUN" -eq 1 ] || echo "OLD: $OLDBIN ($OLDREV, sha256 $(sha256sum "$OLDBIN" | cut -c1-8))"
echo "NEW: $NEWBIN ($NEWREV, sha256 $(sha256sum "$NEWBIN" | cut -c1-8))"
echo "rounds: $ROUNDS, --no-tuned, arm order rotated each round"

# Sets POLY, FB, ARGS for job $1. Returns 1 if its files are missing (the
# job is skipped), 2 for an unknown job and 3 if its factor base cannot be
# generated (both counted as failures).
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
    *) echo "  unknown job $1"; return 2 ;;
  esac
  [ -f "$POLY" ] || return 1
  FB=$W/fb.$1.m$mb
  if [ ! -s "$FB" ]; then
    echo "  generating the $1 factor base (maxbits $mb) ..."
    timeout -k 30 "$RUN_TIMEOUT" "$FBGEN" --poly "$POLY" --out "$FB" --maxbits $mb --device 0 > "$W/fbgen.$1.log" 2>&1 ||
      { echo "  FAIL: fbgen_gpu for $1 ($W/fbgen.$1.log)"; rm -f "$FB"; return 3; }
  fi
}

arm_bin()   { case $1 in OLD) echo "$OLDBIN" ;; *) echo "$NEWBIN" ;; esac; }
arm_flags() { case $1 in NEW) echo "--fill-s0-dyn" ;;
                         NODYN) if [ "$HAS_NOU2" -eq 1 ]; then echo "--no-fill-s0-dyn --no-fill-u2"
                                 else echo "--no-fill-s0-dyn"; fi ;;
                         ATOMU2) echo "--no-fill-s0-dyn" ;;
                         NOU2) echo "--fill-s0-dyn --no-fill-u2" ;;
                         G3) echo "--fill-s0-dyn --fill-gate-shift 3" ;; esac; }

# run JOB ARM ROUND: prints "wall fill apply tdwall rankscan" (ms/q);
# relations -> $W/rel.JOB.ARM, output -> $W/out.JOB.ARM.ROUND.
run() {
  local j=$1 arm=$2 rel=$W/rel.$1.$2 out=$W/out.$1.$2.$3 v rc
  rm -f "$rel" "$rel".part "$rel".part.ckpt "$rel".lock
  # shellcheck disable=SC2046  # ARGS and the arm's flags split on purpose
  (cd "$W" && exec timeout -k 30 "$RUN_TIMEOUT" "$(arm_bin "$arm")" --pipeline --cofactor --no-tuned --verbose-q \
       --device 0 --poly "$POLY" --fb1 "$FB" $ARGS $(arm_flags "$arm") --relations "$rel") > "$out" 2>&1
  rc=$?
  [ $rc -eq 0 ] || { echo "(exit $rc$( [ $rc -eq 124 ] && echo ", timed out after ${RUN_TIMEOUT}s"))"; return 1; }
  # Each arm must have run what it claims.
  case $arm in
    OLD)   ! grep -q 'k_fill_s0_dyn' "$out" || { echo "(OLD ran k_fill_s0_dyn)"; return 1; } ;;
    NEW)   if [ "$DYN" -eq 1 ] && ! grep -q 'runs k_fill_s0_dyn' "$out"; then
             echo "(NEW did not run k_fill_s0_dyn)"; return 1; fi
           if [ "$U2" -eq 1 ] && ! grep -q 'runs k_fill_s0_dyn.*interleaved uint2 records' "$out"; then
             echo "(NEW did not get uint2 records this time)"; return 1; fi ;;
    NOU2)  grep -q 'runs k_fill_s0_dyn.*separate record and index arrays (--no-fill-u2)' "$out" ||
             { echo "(NOU2 did not run k_fill_s0_dyn with separate arrays)"; return 1; } ;;
    NODYN) grep -q -- '--fill-s0-dyn: off (--no-fill-s0-dyn)' "$out" || { echo "(NODYN still ran k_fill_s0_dyn)"; return 1; }
           ! grep -q 'runs k_fill_atomic.*interleaved uint2 records' "$out" || { echo "(NODYN got uint2 records)"; return 1; } ;;
    ATOMU2) grep -q 'off (--no-fill-s0-dyn); side-0 fill runs k_fill_atomic (.*interleaved uint2 records)' "$out" ||
             { echo "(ATOMU2 did not run k_fill_atomic with uint2 records)"; return 1; } ;;
    G3)    grep -qE -- '--fill-gate: .*1 gate bit per 8 positions' "$out" || { echo "(G3 did not run gate shift 3)"; return 1; } ;;
  esac
  v=$(awk '/wall clock per q, COMPLETE/ {w=$(NF-1)}
           /^      fill / && $3 == "ms" {f=$2}
           /^      apply / && $3 == "ms" {a=$2}
           /^    TD \+ classify, wall / && $6 == "ms" {t=$5}
           /^      rank scan \(shared\) / && $5 == "ms" {k=$4}
           END {print w, f, a, t, k}' "$out")
  # side 0's own fill, event-timed per q (--verbose-q), median over the band:
  # the number nsys would give, without nsys (often blocked on rentals)
  s0=$(awk '/^  side 0: transform / {for (i = 1; i < NF; i++) if ($i == "fill") {print $(i + 1); break}}' "$out")
  [ -n "$s0" ] || { echo "(no --verbose-q side-0 lines)"; return 1; }
  v="$v $(printf '%s\n' "$s0" | median)"
  echo "$v" | grep -qE '^[0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+ [0-9.]+$' || { echo "(unparsed: $v)"; return 1; }
  echo "$v"
}

median() { sort -g | awk '{v[NR]=$1} END {if (NR%2) print v[(NR+1)/2]; else print (v[NR/2]+v[NR/2+1])/2}'; }
pct() { awk -v o="$1" -v n="$2" 'BEGIN {printf "%+.2f%%", (n/o-1)*100}'; }

GPUNAME=""; summary=""; skipped=""; prof_job=""; prof_arms=""
for j in $JOBS; do
  echo; echo "=== $j"
  job "$j"; jr=$?
  if [ $jr -eq 1 ]; then echo "  skipped: files not found"; skipped="$skipped $j"; continue; fi
  [ $jr -eq 0 ] || { fail=$((fail+1)); continue; }
  # Warm-up on NEW: what this card does on this job decides the arms.
  DYN=0; U2=0
  v=$(run "$j" NEW 0) || { echo "  FAIL: warm-up $v ($W/out.$j.NEW.0)"; fail=$((fail+1)); continue; }
  wo=$W/out.$j.NEW.0
  dl=$(grep -m1 -oE 'dev 0: [^,)]+' "$wo"); [ -n "$dl" ] && GPUNAME=${dl#dev 0: }
  grep -m1 -E '^grid: .* for fill' "$wo" | sed 's/^/  /'
  grep -m1 -E '^tuned-plan: ' "$wo" | sed 's/^/  /'
  grep -m1 -E -- '^  --fill-gate: ' "$wo"
  grep -m1 -E -- '^  --fill-s0-dyn: ' "$wo"
  grep -q 'runs k_fill_s0_dyn' "$wo" && DYN=1
  grep -q 'runs k_fill_s0_dyn.*interleaved uint2 records' "$wo" && U2=1
  if [ "$U2RUN" -eq 1 ]; then arms="NEW"; else arms="OLD NEW"; fi
  [ "$DYN" -eq 1 ] && arms="$arms NODYN"
  [ "$U2" -eq 1 ] && [ "$HAS_ATOMU2" -eq 1 ] && arms="$arms ATOMU2"
  if [ "$U2" -eq 1 ] && [ "$HAS_NOU2" -eq 1 ]; then arms="$arms NOU2"
  elif [ "$DYN" -eq 1 ] && [ "$U2" -eq 0 ]; then echo "  no uint2 records on this job here (free VRAM): no NOU2 arm"
  elif [ "$DYN" -eq 1 ]; then echo "  NEW does not know --no-fill-u2: no NOU2 arm"; fi
  [ "$U2RUN" -eq 1 ] || ! grep -qE -- "--fill-gate: .*1 gate bit per 4 positions, this card's default" "$wo" ||
    arms="$arms G3"
  if [ "$DYN" -eq 0 ] && [ "$U2RUN" -eq 1 ]; then
    echo "  k_fill_s0_dyn does not run on this job here: nothing to compare without OLD"; continue
  fi
  [ "$DYN" -eq 1 ] || echo "  k_fill_s0_dyn does not run on this job here: OLD vs NEW only"
  [ "$DYN" -eq 1 ] && [ -z "$prof_job" ] && { prof_job=$j; prof_arms=$arms; }
  read -r -a A <<< "$arms"; n=${#A[@]}
  : > "$W/res.$j"; ok_rounds=0; ident=0
  for r in $(seq 1 "$ROUNDS"); do
    off=$(( (r - 1) % n )); line="  r$r:"; rfail=0; rvals=""
    for i in $(seq 0 $((n - 1))); do
      a=${A[$(( (i + off) % n ))]}
      v=$(run "$j" "$a" "$r") || { echo "  FAIL: $a round $r: $v ($W/out.$j.$a.$r)"; fail=$((fail+1)); rfail=1; break; }
      rvals="$rvals$r $a $v"$'\n'
      set -- $v; line="$line $a $1 |"
    done
    [ "$rfail" -eq 0 ] || continue
    printf '%s' "$rvals" >> "$W/res.$j"
    ok_rounds=$((ok_rounds+1))
    diff=""
    for a in "${A[@]}"; do
      [ "$a" = NEW ] && continue
      cmp -s "$W/rel.$j.NEW" "$W/rel.$j.$a" || diff="$diff $a"
    done
    if [ -z "$diff" ]; then ident=$((ident+1)); rc="relations identical"
    else rc="RELATIONS DIFFER from NEW:$diff"; fail=$((fail+1)); fi
    echo "$line $rc ($(wc -l < "$W/rel.$j.NEW") relations)"
  done
  [ "$ok_rounds" -gt 0 ] || { echo "==> $j: NO COMPLETED ROUNDS"; continue; }
  med() { awk -v a="$1" -v k="$2" '$2==a {print $k}' "$W/res.$j" | median; }
  # rounds in which arm $1's wall beat arm $2's
  beats() { awk -v x="$1" -v y="$2" '$2==x {w[$1]=$3} $2==y {o[$1]=$3}
            END {for (r in w) if (r in o) {n++; if (w[r] < o[r]) b++} printf "%d of %d", b, n}' "$W/res.$j"; }
  wn=$(med NEW 3)
  blk=$(printf '%s on %s, medians of %d rounds (ms/q; relations identical in %d of %d rounds)\n' \
          "$j" "${GPUNAME:-this card}" "$ok_rounds" "$ident" "$ok_rounds"
        printf '  %-6s %9s  %-40s %8s %8s %8s %9s %8s\n' arm wall "" fill apply "TD wall" "rank scan" "s0 fill"
        for a in "${A[@]}"; do
          wa=$(med "$a" 3)
          case $a in
            OLD)   note="$(pct "$wa" "$wn") NEW vs OLD, NEW faster in $(beats NEW OLD)" ;;
            NEW)   note="" ;;
            NODYN) note="$(pct "$wa" "$wn") NEW vs NODYN, NEW faster in $(beats NEW NODYN)" ;;
            NOU2)  note="$(pct "$wa" "$wn") NEW vs NOU2, NEW faster in $(beats NEW NOU2)" ;;
            ATOMU2) note="$(pct "$wa" "$wn") NEW vs ATOMU2, NEW faster in $(beats NEW ATOMU2)" ;;
            G3)    note="$(pct "$wa" "$wn") NEW vs G3, NEW faster in $(beats NEW G3)" ;;
          esac
          printf '  %-6s %9.2f  %-40s %8.2f %8.2f %8.2f %9.2f %8.2f\n' "$a" "$wa" "$note" \
            "$(med "$a" 4)" "$(med "$a" 5)" "$(med "$a" 6)" "$(med "$a" 7)" "$(med "$a" 8)"
        done
        # the dyn grid alone: k_fill_s0_dyn without uint2 against k_fill_atomic
        if [[ " ${A[*]} " == *" NOU2 "* && " ${A[*]} " == *" NODYN "* ]]; then
          printf '  NOU2 vs NODYN (dyn grid alone): %s, NOU2 faster in %s\n' \
            "$(pct "$(med NODYN 3)" "$(med NOU2 3)")" "$(beats NOU2 NODYN)"
        fi
        if [[ " ${A[*]} " == *" ATOMU2 "* && " ${A[*]} " == *" NODYN "* ]]; then
          printf '  ATOMU2 vs NODYN (uint2 on k_fill_atomic): %s, ATOMU2 faster in %s\n' \
            "$(pct "$(med NODYN 3)" "$(med ATOMU2 3)")" "$(beats ATOMU2 NODYN)"
        fi
        # sm_86 at logI 16 ships ATOMU2 (finding 186): everything since row 64 there
        if [[ " ${A[*]} " == *" ATOMU2 "* && " ${A[*]} " == *" OLD "* ]]; then
          printf '  ATOMU2 vs OLD (the default on sm_86 at logI 16): %s, ATOMU2 faster in %s\n' \
            "$(pct "$(med OLD 3)" "$(med ATOMU2 3)")" "$(beats ATOMU2 OLD)"
        fi)
  printf '%s\n' "$blk" | sed 's/^/==> /'
  summary="$summary$blk"$'\n'
done

# Optional nsys on the first job where k_fill_s0_dyn runs: side-0 fill kernel
# times per arm, and whether TD's bitmap prep stretches (finding 178 saw the
# 589824 grid starve TD on the 3060). 6 q, no --cofactor. Not counted in fail.
if [ "$SKIP_PROF" != 1 ] && [ -n "$prof_job" ] && job "$prof_job"; then
  echo; echo "=== nsys ($prof_job, 6 q, optional)"
  if [ -n "$NSYS" ]; then
    for a in $prof_arms; do
      rep=$W/nsys.$prof_job.$a
      rm -f "$rep.nsys-rep" "$rep.sqlite"
      # shellcheck disable=SC2046
      if (cd "$W" && timeout -k 10 300 "$NSYS" profile --trace=cuda --sample=none --cpuctxsw=none -f true -o "$rep" \
          "$(arm_bin "$a")" --pipeline --no-tuned --device 0 --poly "$POLY" --fb1 "$FB" $ARGS --nq 6 \
          $(arm_flags "$a")) > "$W/nsys.$prof_job.$a.log" 2>&1; then
        echo "  [$a]"
        st=$("$NSYS" stats --report cuda_gpu_kern_sum "$rep.nsys-rep" 2>/dev/null ||
             "$NSYS" stats --report gpukernsum "$rep.nsys-rep" 2>/dev/null || true)
        printf '%s\n' "$st" |
          grep -E 'Time ?\(%\)|k_fill_s0_dyn|k_fill_atomic|k_apply|k_record_scan|k_group_counts|k_emit_ranked|k_build_summary_g|k_resieve' |
          cut -c1-180 | sed 's/^/    /'
      else
        echo "  [$a] nsys failed (skipped; see $W/nsys.$prof_job.$a.log)"
      fi
    done
  else
    echo "  nsys: not installed or not usable on this host (skipped)"
  fi
fi

echo
echo "=== SUMMARY ROW 64 (${GPUNAME:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)}; OLD $OLDREV -> NEW $NEWREV, run with --fill-s0-dyn)"
printf '%s' "$summary"
[ -z "$skipped" ] || echo "skipped (files not found):$skipped"
echo "ab_r64: $fail failed; log $LOG"
[ "$fail" -eq 0 ]
