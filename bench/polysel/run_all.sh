#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# Sequential schedule of the whole comparison (each cell = all engines + sieve yields); see run_matrix.py.
cd $REPO
L=third_party/work/polysel/runs; mkdir -p $L
for cell in "c100 1 0" "c100 1 1" "c100 1 2" "c100 3 0" "c110 1 0" "c110 1 1" "c110 1 2" "c110 3 0" \
            "c120 1 0" "c120 1 1" "c120 1 2" "c120 3 0" "c135 1 0" "c135 3 0" "c135 1 1" "c150 1 0"; do
  set -- $cell
  [ -s $L/m_$1_$2_$3.done ] && continue
  python3 bench/polysel/run_matrix.py $1 $2 $3 > $L/m_$1_$2_$3.log 2>&1 && touch $L/m_$1_$2_$3.done
done
