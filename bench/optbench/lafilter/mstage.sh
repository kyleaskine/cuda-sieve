#!/usr/bin/env bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)
# usage: mstage.sh DIR STAGE THREADS [TAG] [MSIEVE_BIN] [extra msieve args...]
# Runs msieve -ncN (STAGE = nc1|nc2|nc3) in DIR, with `-t THREADS`; output to DIR/STAGE[.TAG].out,
# a one-line record (wall s, max RSS MB, load before/after) appended to bench/optbench/lafilter/stages.tsv.
# nc2 with a CUDA msieve (MSIEVE_BIN=third_party/msieve-cuda/msieve) must be run under the GPU lock:
#   set GPULOCK=1 to wrap it in `flock -o`.
set -uo pipefail
R=$REPO
d=$1; st=$2; t=$3; tag=${4:-}; bin=${5:-$R/third_party/msieve/msieve}; shift 5 2>/dev/null || shift $#
bin=$(readlink -f "$bin"); cd "$d"; touch msieve.log
out=$st${tag:+.$tag}.out
n0=$(wc -l < msieve.log 2>/dev/null || echo 0)
l0=$(cut -d' ' -f1-3 /proc/loadavg)
pre=""; [[ ${GPULOCK:-0} == 1 ]] && pre="flock -o ${GPU_LOCK:-$REPO/bench/optbench/out/.gpu.lock}"
s=$(date +%s.%N)
$pre /usr/bin/time -v -o time.$st${tag:+.$tag}.txt $bin -s msieve.dat -l msieve.log -nf msieve.fb -t $t -v -$st "$@" > $out 2>&1
rc=$?
e=$(date +%s.%N)
tail -n +$((n0+1)) msieve.log > log.$st${tag:+.$tag}.txt
wl=$(awk '/Elapsed/{n=split($NF,a,":"); t=0; for(i=1;i<=n;i++) t=t*60+a[i]; print t}' time.$st${tag:+.$tag}.txt)
rss=$(awk '/Maximum resident/{print int($6/1024)}' time.$st${tag:+.$tag}.txt)
printf "%s\t%s\t%s\tt=%s\t%s\twall_in_lock=%.1f\trss_mb=%s\trc=%s\tload_before=%s\tload_after=%s\n" "$(basename $d)" $st "${tag:-}" $t "$(basename $bin)" $wl "$rss" $rc "$l0" "$(cut -d' ' -f1-3 /proc/loadavg)" >> $R/bench/optbench/lafilter/stages.tsv
tail -3 $out
