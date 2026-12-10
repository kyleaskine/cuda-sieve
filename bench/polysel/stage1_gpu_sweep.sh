#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# GPU stage-1 effort knob: stage1_norm scaled by F over a fixed ad range; then -nps (1 thread) on the hits.
# usage: stage1_gpu_sweep.sh NAME AD_LO AD_HI DEFAULT_NORM OUTDIR F...
. $REPO/bench/polysel/numbers.sh
M=$R/bench/polysel/ms1.sh
c=$1; lo=$2; hi=$3; dn=$4; O=$5; shift 5; mkdir -p $O; cd $O
for f in "$@"; do
  sn=$(python3 -c "print('%.4g'%($dn*$f))")
  tag=${c}_gpu_ad${lo}-${hi}_f$f
  line=$($M $tag gpu -np1 "min_coeff=$lo max_coeff=$hi poly_deadline=0 stage1_norm=$sn" 8 ${NUM[$c]})
  w1=$(echo $line | sed 's/.*wall=//'); hits=$(wc -l < $tag.dat.m)
  nline=$(KEEP=1 $M $tag cpu -nps "stage1_norm=$sn" 1 ${NUM[$c]})
  w2=$(echo $nline | sed 's/.*wall=//'); ms=$(wc -l < $tag.dat.ms 2>/dev/null || echo 0)
  best=$(awk '{print $NF}' $tag.dat.ms 2>/dev/null | sort -g | head -1)
  echo -e "$c\tgpu\t$lo-$hi\tf=$f ($sn)\t$w1\t$hits\t$w2\t$ms\t$best" | tee -a stage1_gpu_sweep.tsv
done
