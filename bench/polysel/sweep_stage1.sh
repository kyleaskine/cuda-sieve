#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# Task 1a: wall time vs requested poly_deadline for msieve stage 1 (-np1), CPU and GPU, per size.
# usage: sweep_stage1.sh OUTDIR   (appends to OUTDIR/stage1_deadline.tsv)
. $REPO/bench/polysel/numbers.sh
M=$R/bench/polysel/ms1.sh
O=${1:-$R/third_party/work/polysel/dl}; mkdir -p $O; cd $O
declare -A D=([c100]=15 [c110]=34 [c120]=83 [c135]=500)
for c in c100 c110 c120 c135; do
  d=${D[$c]}
  for cfg in "cpu 1" "gpu 1" "gpu 8"; do
    set -- $cfg; bin=$1; t=$2
    tag=${c}_${bin}_t${t}_d$d
    line=$($M $tag $bin -np1 "poly_deadline=$d" $t ${NUM[$c]})
    ncoef=$(grep -c '^coeff' $tag.out); nm=$(wc -l < $tag.dat.m 2>/dev/null)
    echo -e "$c\t$bin\t$t\t$d\t$(echo $line | sed 's/.*wall=//')\t$ncoef\t$nm\t$(grep -h 'poly select deadline\|polynomial degree' $tag.log | awk '{print $NF}' | tr '\n' ' ')" | tee -a stage1_deadline.tsv
  done
done
