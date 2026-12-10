#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# ms-gpu engine at scaled stage1_norm: gpu_tuned.sh NAME BUDGET DEFAULT_NORM F  -> JSON line + yield line
cd $REPO
c=$1; B=$2; dn=$3; f=$4
sn=$(python3 -c "print('%.4g'%($dn*$f))")
O=third_party/work/polysel/runs/tuned_${c}_f$f
python3 bench/polysel/ms_engine.py ms-gpu $c $O $B --stage1-norm $sn | tail -1 | tee -a third_party/work/polysel/tuned.jsonl | cut -c1-600
python3 bench/polysel/yield.py $c $O/best.poly $O/y --tag tuned_f$f | tail -1 | tee -a third_party/work/polysel/tuned_yield.tsv
