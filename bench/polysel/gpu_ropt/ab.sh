#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd); export REPO
# A/B: stock CADO polyselect_ropt vs the gpu-ropt side binary on our saved root-opt pools.
# Runs alternate stock/gpu, REPS times each, same arguments as gpunfs.py used for the pool.
# The GPU binary runs under the GPU lock (flock -o); the stock one needs no GPU.
# usage: [PIN=0-11] ab.sh <label> <reps> <polyselect_ropt args...>
# PIN: taskset CPU list for both engines (0-11 = the 12600KF P-cores); unset = unpinned, as gpunfs.py runs.
set -u
LABEL=$1; REPS=$2; shift 2
ROOT=$REPO
STOCK=$ROOT/third_party/cado-nfs/build/local/polyselect/polyselect_ropt
GPU=$ROOT/third_party/work/gpu_ropt/polyselect_ropt_gpu
LOCK=${GPU_LOCK:-$REPO/bench/optbench/out/.gpu.lock}
OUT=$ROOT/third_party/work/gpu_ropt/runs
TS=()
[ -n "${PIN:-}" ] && TS=(taskset -c "$PIN")
mkdir -p "$OUT"
for r in $(seq 1 "$REPS"); do
  for eng in stock gpu; do
    f=$OUT/${LABEL}_${eng}_$r
    t0=$(date +%s.%N)
    if [ $eng = stock ]; then
      "${TS[@]}" "$STOCK" "$@" >"$f.out" 2>"$f.err"
    else
      flock -o "$LOCK" "${TS[@]}" "$GPU" "$@" >"$f.out" 2>"$f.err"
    fi
    t1=$(date +%s.%N)
    st=$(grep -h 'Stat:' "$f.out" | sed -E 's/.*took ([0-9.]+)s.*/\1/' | tr '\n' ' ')
    printf '%s\t%s\t%d\twall=%.2f\tstats(total rootsieve s1 tune s2)=%s\n' "$LABEL" "$eng" "$r" \
      "$(echo "$t1 - $t0" | bc)" "$st"
  done
  python3 -I "$ROOT/bench/polysel/gpu_ropt/ropt_compare.py" "$OUT/${LABEL}_stock_$r.out" "$OUT/${LABEL}_gpu_$r.out"
done
