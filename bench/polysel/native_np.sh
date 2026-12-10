#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# Task 1c: msieve's own all-in-one -np (stage 1 + size-opt + root-opt inline) with poly_deadline = the driver's 12% budget.
# GPU rows use the stage-1 norm that works there (c110: 5e16).  Appends to OUT/native_np.tsv:
# size bin threads deadline wall coefficients .p-blocks
. $REPO/bench/polysel/numbers.sh
M=$R/bench/polysel/ms1.sh
O=${1:-$R/third_party/work/polysel/native}; mkdir -p $O; cd $O
run() { c=$1; bin=$2; t=$3; d=$4; extra=$5
  tag=${c}_np_${bin}_t${t}_d$d
  line=$($M $tag $bin -np "poly_deadline=$d $extra" $t ${NUM[$c]})
  nco=$(grep -c '^coeff' $tag.out); npb=$(grep -c '^# norm' $tag.dat.p 2>/dev/null)
  echo -e "$c\t$bin\t$t\t$d\t$(echo $line | sed 's/.*wall=//')\t$nco\t$npb" | tee -a native_np.tsv; }
run c110 cpu 1 34 ""
run c120 cpu 1 83 ""
run c110 gpu 8 34 "stage1_norm=5e16"
run c110 gpu 1 34 "stage1_norm=5e16"
run c120 gpu 8 83 ""
run c120 gpu 1 83 ""
run c135 gpu 8 500 ""
run c135 gpu 1 500 ""
