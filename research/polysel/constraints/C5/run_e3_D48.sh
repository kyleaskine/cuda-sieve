#!/bin/bash
cd /home/harryw/cuda-sieve-experimental/research/polysel/constraints/C5
for dd in 3 4 5 6 7 8 9; do python3 e3_gen.py 48 $dd 13 > e3_D48_d$dd.info; gcc -O2 -o e3_D48_d$dd e3_D48_d$dd.c -lm; done
for dd in 3 4 5; do echo "t=2 d=$dd"; ulimit -v 8388608; timeout 900 nice -n 19 ./e3_D48_d$dd 2 30000 3162 0 1; done
for dd in 6 7 8 9; do echo "t=3 d=$dd"; ulimit -v 8388608; timeout 900 nice -n 19 ./e3_D48_d$dd 3 30000 171 171 1; done
