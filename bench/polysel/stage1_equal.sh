#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# Equal-norm stage-1 throughput: one leading coefficient (or a few), the SAME stage1_norm, msieve CPU (1 thread) vs GPU.
# Then -nps on each hit file (1 thread) and count what survives to a size-optimised polynomial and its best score (last column).
# usage: stage1_equal.sh NAME AD_LO AD_HI STAGE1_NORM OUTDIR
. $REPO/bench/polysel/numbers.sh
M=$R/bench/polysel/ms1.sh
c=$1; lo=$2; hi=$3; sn=$4; O=$5; mkdir -p $O; cd $O
for bin in cpu gpu; do
  tag=${c}_${bin}_ad${lo}-${hi}_n$sn
  a="min_coeff=$lo max_coeff=$hi poly_deadline=0"; [ "$sn" != default ] && a="$a stage1_norm=$sn"
  line=$($M $tag $bin -np1 "$a" 8 ${NUM[$c]})
  w1=$(echo $line | sed 's/.*wall=//'); hits=$(wc -l < $tag.dat.m)
  nline=$(KEEP=1 $M $tag cpu -nps "$( [ "$sn" != default ] && echo stage1_norm=$sn)" 1 ${NUM[$c]})
  w2=$(echo $nline | sed 's/.*wall=//'); ms=$(wc -l < $tag.dat.ms 2>/dev/null || echo 0)
  best=$(awk '{print $NF}' $tag.dat.ms 2>/dev/null | sort -g | head -1)
  echo -e "$c\t$bin\t$lo-$hi\t$sn\t$w1\t$hits\t$w2\t$ms\t$best" | tee -a stage1_equal.tsv
done
