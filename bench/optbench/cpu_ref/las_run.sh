#!/bin/bash
# usage: las_run.sh q0 q1 outprefix   (run from anywhere; works in bench/optbench/cpu_ref)
# CADO las on c147, I=14, algebraic side, 8 threads, the same bounds as oracle/c147.job.
# Needs c147.poly (written from oracle/c147.job: n, skew, c0..c5, Y0, Y1) and raw/c147.roots1.gz
# (makefb -poly c147.poly -lim 33500000 -maxbits 14 -t 2); see README.md.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)
cd "$REPO/bench/optbench/cpu_ref" || exit 1
exec "$REPO/third_party/cado-nfs/build/local/sieve/las" -poly c147.poly -fb1 raw/c147.roots1.gz -lim0 16700000 -lim1 33500000 -lpb0 29 -lpb1 30 -mfb0 56 -mfb1 59 -I 14 -sqside 1 -q0 $1 -q1 $2 -t 8 -out $3.rels -stats-stderr -v 2> $3.log
