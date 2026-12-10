#!/bin/sh
# bench/optbench/run.sh -- fixed-suite timing / A-B harness. See README.md.
#   run.sh prep [--jobs a,b]                       build missing FB caches
#   run.sh run  <bin> [--jobs a,b] [--reps N]      time one binary
#   run.sh ab   <binA> <binB> [--jobs a,b] [--reps N] [--warmup N] [--verify-sample N]
#   run.sh list | run.sh cmdline <bin> [--jobs a]
# <bin> may be a path or a name under bench/optbench/bin/ (e.g. bench.base).
exec python3 "$(dirname "$0")/optbench.py" "$@"
