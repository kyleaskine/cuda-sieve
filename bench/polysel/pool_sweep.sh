#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd); export REPO
# Root optimisation on CADO's own stage-1 pool, msieve -npr (8 processes, best exp_E first) vs pool depth.
# CADO's reference for the same cell is its polyselect_ropt on the best nrkeep (cells.jsonl, engine cado).
cd $REPO
R=third_party/work/polysel/runs
for spec in "c110 c110_x1_w0 15" "c120 c120_x1_w0 20" "c135 c135_x1_w0 48"; do
  set -- $spec
  for mult in 1 4 16; do
    k=$(( $3 * mult ))
    python3 bench/polysel/ms_engine.py hyb-b $1 $R/$2/pool_k$k 3000 --cado-dir $R/$2/cado --nrkeep $k | tail -1 | python3 -c "
import json,sys
r=json.loads(sys.stdin.read()); r['cell']='$2'; r['k']=$k
print(json.dumps(r))" | tee -a third_party/work/polysel/pool.jsonl
  done
done
