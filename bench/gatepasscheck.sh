#!/bin/sh
# gatepasscheck.sh -- identity gate for --fill-gate-passes (forced G),
# --fill-passes, --rec-bytes 2 and --no-resieve-scan.
#
# None of these changes which records the sieve stores, only how: the gated
# side-0 fill in G position bands (a middle band resumes and leaves its walk in
# the same walk_pass array), the
# ungated --fill-passes bands, 16-bit bucket records {offset, class} with the
# log from a per-group table, and side 0's resieve without its record scan.
# So every arm must reproduce the default run's relation file byte for byte.
# An arm that asks for banding or 16-bit records must also print its banner
# line (configured, and for --rec-bytes 2 granted: a job where the logs need
# too many groups falls back to 4-byte records and would test nothing).
#
# Jobs: C143 I13 (one slab, region 13), c183 I15 in one slab (k_fill_atomic /
# k_fill_merged bands) and in five slabs (k_fill_s0_dyn bands), c194 I16 (four
# slabs, where the default already bands the gate on a 4 MB-L2 card).
#
# Needs a card; wired into `check` like cofcheck.
set -e

BENCH=./bench
[ -x "$BENCH" ] || { echo "gatepasscheck: no $BENCH -- run make first"; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

# name|arguments
JOBS='c143-i13|--poly ../oracle/c143.job --logI 13 --J 8192 --region 13 --maxbits 13 --sq-side 1 --lambda0 1.905 --lambda1 1.94 --qrange 2200000: --nq 100
c183-i15|--poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --qrange 130000000: --nq 8
c183-i15-slab|--poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --slab-j 4095 --qrange 130000000: --nq 8
c194-i16|--poly ../oracle/c194.job --fb1 ../oracle/c194.roots1.m16 --logI 16 --J 32768 --qrange 80000023: --nq 3'

ARMS='G1|--fill-gate-passes 1
G2|--fill-gate-passes 2
G3|--fill-gate-passes 3
G8|--fill-gate-passes 8
G3-atomic|--fill-gate-passes 3 --no-fill-s0-dyn
G3-coarse2|--fill-gate-passes 3 --fill-gate-coarse 2
fp3-nogate|--fill-passes 3 --no-fill-gate
r16|--rec-bytes 2
r16-noscan|--rec-bytes 2 --no-resieve-scan
noscan|--no-resieve-scan
r16-G3|--rec-bytes 2 --fill-gate-passes 3'

echo "$JOBS" | while IFS='|' read -r job jargs; do
    # shellcheck disable=SC2086
    $BENCH --pipeline --cofactor $jargs --relations "$TMP/$job.base.rel" \
        > "$TMP/$job.base.out" 2>&1 || { echo "FAIL $job default: exit $?"; tail -5 "$TMP/$job.base.out"; exit 1; }
    echo "$job: default $(wc -l < "$TMP/$job.base.rel") relations"
    echo "$ARMS" | while IFS='|' read -r arm aargs; do
        # shellcheck disable=SC2086
        if ! $BENCH --pipeline --cofactor $jargs $aargs --relations "$TMP/$job.$arm.rel" \
            > "$TMP/$job.$arm.out" 2>&1; then
            echo "FAIL $job $arm: nonzero exit"; tail -5 "$TMP/$job.$arm.out"; exit 1
        fi
        # forced G > 1 must band; the gate banner is printed whenever it does
        g=$(echo " $aargs " | sed -n 's/.* --fill-gate-passes \([0-9]*\) .*/\1/p')
        if [ -n "$g" ] && [ "$g" -gt 1 ] &&
           ! grep -q -- "--fill-gate-passes: side 0's gated fill in $g position bands" "$TMP/$job.$arm.out"; then
            echo "  FAIL $arm: asked for $g gate bands and did not get them"
            grep -h -- "--fill-gate" "$TMP/$job.$arm.out" | head -5
            exit 1
        fi
        case " $aargs " in
            *" --rec-bytes 2 "*)
                if ! grep -q -- "--rec-bytes 2: 16-bit records" "$TMP/$job.$arm.out"; then
                    echo "  FAIL $arm: asked for --rec-bytes 2 and stayed at 4-byte records"
                    grep -h -- "--rec-bytes" "$TMP/$job.$arm.out" | head -3
                    exit 1
                fi ;;
        esac
        if cmp -s "$TMP/$job.base.rel" "$TMP/$job.$arm.rel"; then
            echo "  ok   $arm"
        else
            echo "  FAIL $arm: $(wc -l < "$TMP/$job.$arm.rel") relations, not byte-identical"
            exit 1
        fi
    done || exit 1
done || fail=1

[ $fail -eq 0 ] && echo "gatepasscheck: all arms byte-identical" || echo "gatepasscheck: FAILED"
exit $fail
