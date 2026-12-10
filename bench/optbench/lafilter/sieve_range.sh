#!/usr/bin/env bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)
# usage: sieve_range.sh JOB QMIN QMAX
# Sieves special-q [QMIN,QMAX] with the suite's flags for JOB (bench.head.ca576ed, --pipeline --cofactor,
# shape passes auto), into third_party/work/lafilter/JOB/chunk.QMIN-QMAX.dat, then appends it to msieve.dat.
# The GPU lock is held only for this chunk. Logs "job qmin qmax wall_s(in lock) rc relations load" to sieve_times.tsv.
set -euo pipefail
R=$REPO
job=$1; qmin=$2; qmax=$3
BIN=$R/bench/optbench/bin/bench.head.ca576ed
LOCK=${GPU_LOCK:-$REPO/bench/optbench/out/.gpu.lock}
W=$R/third_party/work/lafilter/$job; mkdir -p $W
row=$(awk -F'\t' -v j=$job '$1==j' $R/bench/optbench/suite.tsv)
IFS=$'\t' read -r name jobf logI flags qstart qspec fb <<<"$row"
[[ $flags == - ]] && flags=""
c=$W/chunk.$qmin-$qmax.dat
cmd="$BIN --pipeline --cofactor --no-tuned --poly $R/$jobf --logI $logI $flags --fb1 $R/$fb --qrange $qmin:$qmax --relations $c --log $W/sieve.runlog --log-every 300"
echo "$cmd" >> $W/sieve_cmds.txt
flock -o $LOCK bash -c 's=$(date +%s.%N); '"$cmd"' > '$W'/sieve.'$qmin-$qmax'.out 2>&1; rc=$?; e=$(date +%s.%N); echo -e "'$job'\t'$qmin'\t'$qmax'\t$(echo "$e - $s" | bc)\t$rc\t$(wc -l < '$c')\tload=$(cut -d" " -f1-3 /proc/loadavg)" >> '$R'/bench/optbench/lafilter/sieve_times.tsv; exit $rc'
cat $c >> $W/msieve.dat && rm $c
