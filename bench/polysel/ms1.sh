#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# ms1.sh TAG BIN FLAG "ARGS" THREADS N  -- run one msieve poly-selection phase, fresh savefile, print wall time.
# BIN: cpu|gpu.  FLAG: -np1|-nps|-npr|-np.  GPU runs take the GPU lock.
set -u
TP=$REPO/third_party
LOCK=${GPU_LOCK:-$REPO/bench/optbench/out/.gpu.lock}
TAG=$1; BIN=$2; FLAG=$3; ARGS=$4; T=$5; N=$6
EXE=$TP/msieve/msieve; [ "$BIN" = gpu ] && EXE=$TP/msieve-cuda/msieve
[ -n "${KEEP:-}" ] || rm -f $TAG.dat* $TAG.log; rm -f $TAG.log $TAG.fb
s=$(date +%s.%N)
if [ "$BIN" = gpu ]; then PRE="flock -o $LOCK"; else PRE=""; fi
$PRE $EXE $FLAG "$ARGS" -t $T -v -s $TAG.dat -l $TAG.log -nf $TAG.fb $N > $TAG.out 2>&1
rc=$?
e=$(date +%s.%N)
echo "$TAG bin=$BIN flag=$FLAG args=[$ARGS] t=$T rc=$rc wall=$(echo "$e - $s" | bc -l | cut -c1-7)"
