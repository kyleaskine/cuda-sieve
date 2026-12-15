#!/bin/bash
# usage: run.sh SIZE [tmax]   (one tool call: <= 10 min).  CPU subprocesses are wrapped by t0lib.cpu(); the yield runs
# take the GPU lock inside bench/polysel/yield.py (flock -o).
cd /home/harryw/cuda-sieve-experimental/research/polysel/T0_data
exec timeout 595 python3 scripts/campaign.py $1 --tmax ${2:-450}
