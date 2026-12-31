#!/bin/sh
# schedcheck.sh -- identity + engagement gate for two scheduling-only changes.
# Neither changes which records the sieve writes or which relations come out,
# so every arm must reproduce, byte for byte, the file the configuration it
# replaces produces. Both are proved on ONE binary: each has a PIPE_TEST_ hook
# that restores the old value, so the base arm is the old scheduling decision
# running in the same build, and no arm can pass by not having changed.
#
#   (a) Row 76's rank scan ahead (pipeline.cuh, `preranked`). The bound on
#       rk_nb is d_bsum's capacity (C.nb), not the literal 1024 it used to be.
#       1024 is neither the buffer's size nor a limit of k_scan_pass2, which
#       scans in TD_SCAN2_CHUNK passes, and pipe_td_phase1 already runs the
#       same three kernels at the same rk_nb with no bound at all. The old
#       bound switched row 76 off for every 1-slab plan at xmax >= 2^29, and
#       with it skip_sync, so those plans also paid an unconditional
#       cudaStreamSynchronize(0). PIPE_TEST_RK_NB_MAX=1024 restores it.
#
# A second change, k_apply_ovf_dense's grid, was measured on 2026-12-30 and
# REVERTED: one resident wave cost snfs301 +3.75%. The gate keeps snfs301 and
# the non-empty-overflow coverage check from that round, because the heaviest
# shape is still the one most worth proving byte-identical.
#
# The jobs cover what each change branches on. For (a) that is the slab plan
# and xmax: `new` jobs are 1-slab plans at xmax >= 2^29, where only the new
# bound admits row 76 -- the gate requires the line to appear in the new arm
# AND be absent from the base arm, so an arm that silently did nothing fails
# rather than passes. `both` jobs are 1-slab plans below 2^29, where row 76
# was already on and must stay on in both arms (a hook that over-reached would
# show up here). `none` jobs are slabbed plans, where `preranked` requires
# !SLABBED and the line must appear in neither.
#
# For (b) the trap is that on every GNFS job in work/profile-20261230 the
# overflow kernel exits immediately, so an all-GNFS gate would only ever test
# the empty path and would pass with the grid change untested where it does
# work. snfs301 overflows ~38% of its side-0 rows for real (PIPE_TEST_SPARSE_
# MAX_NS is compile-time, so it cannot be forced here), and the gate REQUIRES
# at least one job to report a non-zero dense fallback and requires the count
# to agree between the arms.
#
# NEEDS A CARD, so this is NOT in `check`. Run from bench/.
#   sh schedcheck.sh

set -e

# BENCH may name a candidate build (an out-of-tree one, so the installed
# binary a BOINC client execs is never the thing under test); the paths below
# are relative to bench/, so run it from there whichever binary is used.
BENCH=${BENCH:-./bench}
[ -x "$BENCH" ] || { echo "schedcheck: no $BENCH -- run make first"; exit 1; }

# --no-slab-calib: the slab plan decides whether `preranked` can run at all,
# so a plan measured on the card would make the rank-scan expectations below
# card-dependent and could compare two arms across different plans. Probed
# from --help so a build predating the flag still runs unchanged.
NOCAL=$("$BENCH" --help 2>/dev/null | grep -q -- '--no-slab-calib' && echo --no-slab-calib || true)

# Saved tuning would change the slab plan and the card defaults under us.
XDG_CONFIG_HOME=/nonexistent
export XDG_CONFIG_HOME

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0
nchk=0
nran=0
nnew=0
novf=0

# name|rank-expectation|base-arm cap|arguments
#
# `cap` is what the base arm forces PIPE_TEST_RK_NB_MAX to. It matters: with
# cap=1024 the hook only changes behaviour where the real bound (C.nb) admits
# an rk_nb that 1024 rejects, which is ONLY the 1-slab plans at xmax >= 2^29.
# On every other job both arms would execute identical code and `cmp` would
# compare a run against itself -- an identity PASS that can catch
# nondeterminism but says nothing about the change. So the small 1-slab plans
# use a cap BELOW their own rk_nb (c147 256, c183-j8192 1024, both > 64),
# which forces row 76 off in the base arm and makes them true A/Bs.
#
#   rank = new   row 76 ON under the real bound, OFF in the base arm: a real
#                differential. c183-i15-j16384 at cap=1024 reproduces the
#                shipped bug exactly; the cap=64 jobs force the same path.
#   rank = both  row 76 on in BOTH arms: proves the hook does not over-reach
#                where rk_nb already fits. NOT identity evidence.
#   rank = none  slabbed, `preranked` needs !SLABBED, so off in both arms and
#                the hook cannot act. NOT identity evidence -- these two rows
#                are a determinism check plus the overflow-path coverage that
#                nothing else provides.
JOBS='c135-i13|both|1024|--poly ../oracle/c135.job --fb1 ../work/c135/c135.roots1.m13 --logI 13 --region 13 --J 4096 --sq-side 1 --qrange 1500000: --nq 60
c147-i14|new|64|--poly ../oracle/c147.job --fb1 ../oracle/c147.fb1 --logI 14 --region 14 --J 4096 --sq-side 1 --qrange 4000000: --nq 40
c183-i15-j8192|new|64|--poly ../oracle/c183.poly --fb1 ../oracle/c183.fb1 --logI 15 --region 14 --J 8192 --sq-side 1 --qrange 120000000: --nq 6
c183-i15-j16384|new|1024|--poly ../oracle/c183.poly --fb1 ../oracle/c183.fb1 --logI 15 --region 14 --J 16384 --sq-side 1 --qrange 120000000: --nq 6
c194-i16|none|64|--poly ../oracle/c194.job --fb1 ../oracle/c194.roots1.m16 --logI 16 --region 14 --J 32768 --sq-side 1 --qrange 120000000: --nq 2
snfs301-i16|none|64|--poly ../work/snfs301/snfs301.job --logI 16 --region 14 --J 32768 --sq-side 1 --qrange 60000000: --nq 2'

say() { printf '%-6s %-16s %s\n' "$1" "$2" "$3"; }
ck()  { nchk=$((nchk + 1)); if [ "$1" = 0 ]; then say PASS "$2" "$3"; else say FAIL "$2" "$3"; fail=1; fi; }

echo "[schedcheck] row 76's rk_nb bound: identity + engagement (grid change reverted, finding 194)"
echo

OLDIFS=$IFS
IFS='
'
for jrow in $JOBS; do
    IFS=$OLDIFS
    jname=${jrow%%|*}
    jrest=${jrow#*|}
    jrank=${jrest%%|*}
    jrest=${jrest#*|}
    jcap=${jrest%%|*}
    jargs=${jrest#*|}

    # Missing inputs are SKIPPED, never silently passed: a gate that reports
    # success on a job it never ran is worse than one that says it was short.
    jmiss=
    for jf in $(printf '%s\n' "$jargs" | tr ' ' '\n' | grep '^\.\./'); do
        [ -e "$jf" ] || jmiss="$jmiss $jf"
    done
    if [ -n "$jmiss" ]; then
        say SKIP "$jname" "missing input:$jmiss"
        IFS='
'
        continue
    fi

    for arm in base new; do
        if [ "$arm" = base ]; then
            PIPE_TEST_RK_NB_MAX=$jcap
            export PIPE_TEST_RK_NB_MAX
        else
            unset PIPE_TEST_RK_NB_MAX
        fi
        # --sparse-apply explicitly, never the card default: it is on by
        # default only on sm_86/89/90/120, so on sm_75 or sm_80 the overflow
        # grid line this gate greps would simply be absent and check 3 would
        # fail for the card rather than for the change. cofcheck.sh states it
        # on every sparse arm for the same reason.
        if ! $BENCH --pipeline --cofactor --no-tuned $NOCAL --device 0 \
                    --sparse-apply \
                    $jargs --relations "$TMP/$jname.$arm.txt" \
                    > "$TMP/$jname.$arm.log" 2>&1; then
            ck 1 "$jname" "$arm arm exited non-zero (see log tail below)"
            tail -5 "$TMP/$jname.$arm.log" | sed 's/^/         /'
        fi
    done
    unset PIPE_TEST_RK_NB_MAX

    if [ ! -s "$TMP/$jname.new.txt" ] || [ ! -s "$TMP/$jname.base.txt" ]; then
        ck 1 "$jname" "an arm produced no relations at all"
        IFS='
'
        continue
    fi
    nran=$((nran + 1))

    # ---- 1. the only thing that must not change --------------------------
    if cmp -s "$TMP/$jname.base.txt" "$TMP/$jname.new.txt"; then
        ck 0 "$jname" "relations byte-identical ($(wc -l < "$TMP/$jname.new.txt" | tr -d ' ') lines)"
    else
        ck 1 "$jname" "relations DIFFER"
    fi

    # ---- 2. row 76: did the arm measure what it claims? ------------------
    rk_new=0; rk_base=0
    grep -q 'rank scan ahead' "$TMP/$jname.new.log"  && rk_new=1
    grep -q 'rank scan ahead' "$TMP/$jname.base.log" && rk_base=1
    case $jrank in
    new)
        if [ "$rk_new" = 1 ] && [ "$rk_base" = 0 ]; then
            nnew=$((nnew + 1))
            ck 0 "$jname" "rank scan ahead: on under the capacity bound, off under $jcap"
        else
            ck 1 "$jname" "rank scan ahead: expected on/off, got new=$rk_new base=$rk_base"
        fi ;;
    both)
        if [ "$rk_new" = 1 ] && [ "$rk_base" = 1 ]; then
            ck 0 "$jname" "rank scan ahead: on in both arms at cap $jcap (hook does not over-reach)"
        else
            ck 1 "$jname" "rank scan ahead: expected on in both, got new=$rk_new base=$rk_base"
        fi ;;
    none)
        if [ "$rk_new" = 0 ] && [ "$rk_base" = 0 ]; then
            ck 0 "$jname" "rank scan ahead: off in both arms (slabbed plan)"
        else
            ck 1 "$jname" "rank scan ahead: expected off in both, got new=$rk_new base=$rk_base"
        fi ;;
    *)  ck 1 "$jname" "unknown rank expectation '$jrank'" ;;
    esac

    # ---- 3. the overflow kernel did real work, identically in both arms --
    o_new=$(sed -n 's/.*dense fallback: \([0-9][0-9]*\) block.*/\1/p' \
            "$TMP/$jname.new.log" | tail -1)
    o_base=$(sed -n 's/.*dense fallback: \([0-9][0-9]*\) block.*/\1/p' \
             "$TMP/$jname.base.log" | tail -1)
    if [ -n "$o_new" ] && [ -n "$o_base" ]; then
        if [ "$o_new" != "$o_base" ]; then
            ck 1 "$jname" "dense fallback blocks differ: new=$o_new base=$o_base"
        elif [ "$o_new" -gt 0 ]; then
            novf=$((novf + 1))
            ck 0 "$jname" "dense fallback ran for real: $o_new blocks, same in both arms"
        fi
    fi

    IFS='
'
done
IFS=$OLDIFS

# ---- the gate's own coverage, so it cannot pass vacuously ----------------
echo
ck $([ "$nran" -gt 0 ] && echo 0 || echo 1) "coverage" \
   "$nran job(s) ran both arms"
ck $([ "$nnew" -ge 3 ] && echo 0 || echo 1) "coverage" \
   "$nnew job(s) were REAL differentials: row 76 on in one arm, off in the other (the both/none rows compare a run against itself)"
ck $([ "$novf" -gt 0 ] && echo 0 || echo 1) "coverage" \
   "$novf job(s) exercised a NON-EMPTY k_apply_ovf_dense (needs snfs301)"

echo
if [ "$fail" = 0 ]; then
    echo "schedcheck: all $nchk checks passed ($nran jobs, both arms byte-identical)"
else
    echo "schedcheck: FAILED ($nchk checks run)"
fi
exit $fail
