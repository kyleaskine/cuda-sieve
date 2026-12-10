#!/usr/bin/env bash
# usage: sieve_seq.sh JOB QSTART STEP NCHUNKS   -- sieve NCHUNKS consecutive q chunks of width STEP
set -e
D=$(dirname "$0"); job=$1; q=$2; step=$3; n=$4
for ((i=0;i<n;i++)); do $D/sieve_range.sh $job $q $((q+step-1)); q=$((q+step)); done
echo "next qstart $q"
