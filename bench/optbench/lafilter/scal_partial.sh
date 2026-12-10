#!/usr/bin/env bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)
# usage: scal_partial.sh SRCDIR THREADS SECONDS   -- run msieve -nc2 -t THREADS for SECONDS in a scratch copy (own .chk),
# report fraction of Lanczos done, implied full Lanczos time. Appends to scal_partial.tsv.
set -uo pipefail
R=$REPO; src=$1; t=$2; secs=$3
d=$R/third_party/work/lafilter/scal-$(basename $src)-t$t; rm -rf $d; mkdir -p $d; cd $d
ln -s $src/msieve.dat msieve.dat; cp $src/msieve.fb $src/worktodo.ini $src/msieve.dat.cyc .
l0=$(cut -d' ' -f1-3 /proc/loadavg); s=$(date +%s)
timeout -s INT $secs $R/third_party/msieve/msieve -s msieve.dat -l msieve.log -nf msieve.fb -t $t -v -nc2 > nc2.out 2>&1
e=$(date +%s)
ts=$(grep "commencing Lanczos" msieve.log | tail -1 | cut -c1-24)
ls0=$(date -d "$ts" +%s)
frac=$(tr '\r' '\n' < nc2.out | grep -o "completed [0-9]* of [0-9]*" | tail -1 | awk '{printf "%.5f", $2/$4}')
lan=$(( e - ls0 ))
echo -e "$(basename $src)\tt=$t\tlanczos_s_run=$lan\tfrac=$frac\timplied_full_lanczos_s=$(echo "$lan/$frac" | bc -l | cut -c1-8)\tload_before=$l0\tload_after=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a $R/bench/optbench/lafilter/scal_partial.tsv
rm -f $d/msieve.dat.chk
