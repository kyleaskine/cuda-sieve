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
nskip=0
nrsskip=0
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
#
# 9m5q4-i16-sq0 is NFS@Home cuda-queue WU id 38 (9^685-5^685 Aurifeuillian L,
# Homogeneous_Cunningham, SNFS difficulty "261 (quartic)", 962M relations,
# COMPLETED), pulled from queue_api.php and kept in oracle/ -- tracked, so this
# row runs everywhere rather than SKIPPING for want of a local work/. See
# oracle/README.md. It is here for four things no other row covers:
#   - RATIONAL-DOMINANT: mfbr 96 / lpbr 34 against mfba 63 / lpba 32, so side 0
#     -- the side the record scan walks -- is the hard one (norm - bound +104.7
#     against side 1's -24.7), which is the regime finding 195's early-out is
#     for. 50.2% of its regions are empty, second only to snfs301.
#   - the only --sq-side 0 row: every other job sieves side 1, so until this
#     one nothing exercised the side assignment the live SNFS jobs actually use.
#   - a NON-MONIC rational poly (Y1 = -5^68); every other row has Y1 = 1.
#   - degree 4; every other row is degree 5 or 6.
JOBS='c135-i13|both|1024|--poly ../oracle/c135.job --fb1 ../work/c135/c135.roots1.m13 --logI 13 --region 13 --J 4096 --sq-side 1 --qrange 1500000: --nq 60
c147-i14|new|64|--poly ../oracle/c147.job --fb1 ../oracle/c147.fb1 --logI 14 --region 14 --J 4096 --sq-side 1 --qrange 4000000: --nq 40
c183-i15-j8192|new|64|--poly ../oracle/c183.poly --fb1 ../oracle/c183.fb1 --logI 15 --region 14 --J 8192 --sq-side 1 --qrange 120000000: --nq 6
c183-i15-j16384|new|1024|--poly ../oracle/c183.poly --fb1 ../oracle/c183.fb1 --logI 15 --region 14 --J 16384 --sq-side 1 --qrange 120000000: --nq 6
c194-i16|none|64|--poly ../oracle/c194.job --fb1 ../oracle/c194.roots1.m16 --logI 16 --region 14 --J 32768 --sq-side 1 --qrange 120000000: --nq 2
snfs301-i16|none|64|--poly ../work/snfs301/snfs301.job --logI 16 --region 14 --J 32768 --sq-side 1 --qrange 60000000: --nq 2
9m5q4-i16-sq0|none|64|--poly ../oracle/9m5_685L.job --logI 16 --region 14 --J 16384 --sq-side 0 --qrange 100000000: --nq 20'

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

    for arm in base new norsk; do
        unset PIPE_TEST_RK_NB_MAX PIPE_TEST_NO_RSCAN_SKIP
        case $arm in
        base)  PIPE_TEST_RK_NB_MAX=$jcap;    export PIPE_TEST_RK_NB_MAX ;;
        norsk) PIPE_TEST_NO_RSCAN_SKIP=1;    export PIPE_TEST_NO_RSCAN_SKIP ;;
        esac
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
    unset PIPE_TEST_RK_NB_MAX PIPE_TEST_NO_RSCAN_SKIP

    if [ ! -s "$TMP/$jname.new.txt" ] || [ ! -s "$TMP/$jname.base.txt" ] \
       || [ ! -s "$TMP/$jname.norsk.txt" ]; then
        ck 1 "$jname" "an arm produced no relations at all"
        IFS='
'
        continue
    fi
    nran=$((nran + 1))

    # ---- 1. the only thing that must not change --------------------------
    if cmp -s "$TMP/$jname.base.txt" "$TMP/$jname.new.txt" \
       && cmp -s "$TMP/$jname.norsk.txt" "$TMP/$jname.new.txt"; then
        ck 0 "$jname" "relations byte-identical across all 3 arms ($(wc -l < "$TMP/$jname.new.txt" | tr -d ' ') lines)"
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

    # ---- 3. the record scans' empty-region early-out (finding 195) -------
    # The share must be PRESENT with the skip on and ABSENT with it off: a
    # count alone would pass while the early-out sat enabled and never fired.
    # --resieve-scan is granted per run from live cudaMemGetInfo
    # (pipeline.cuh), so on a card with less free VRAM than this was written on
    # it is refused and NO arm prints a share. That is the card, not the
    # change: SKIP the job rather than fail it -- and rather than pass it,
    # which is what a one-sided grant would otherwise do. Same hazard the
    # --sparse-apply note above describes.
    g_new=$(grep -c 'resieved from its own records' "$TMP/$jname.new.log" 2>/dev/null || true)
    g_off=$(grep -c 'resieved from its own records' "$TMP/$jname.norsk.log" 2>/dev/null || true)
    sk_new=$(sed -n 's/.*empty-region skip *\([0-9]*\) of \([0-9]*\) regions (\([0-9.]*\)%).*/\1 \2 \3/p' \
             "$TMP/$jname.new.log" | tail -1)
    # On digits: 'empty-region skip *[0-9]* of' also matches "skip off:",
    # letting [0-9]* take nothing and " of" eat " of"f.
    sk_off=$(grep -c 'empty-region skip  *[0-9][0-9]* of [0-9]' "$TMP/$jname.norsk.log" 2>/dev/null || true)
    [ -n "$sk_off" ] || sk_off=0
    sk_why=$(grep -c 'empty-region skip  *off: PIPE_TEST_NO_RSCAN_SKIP' "$TMP/$jname.norsk.log" 2>/dev/null || true)
    [ -n "$sk_why" ] || sk_why=0
    if [ "${g_new:-0}" = 0 ] || [ "${g_off:-0}" = 0 ]; then
        nrsskip=$((nrsskip + 1))
        printf 'SKIP   %-16s %s\n' "$jname" \
            "--resieve-scan not granted in both arms on this card (new=${g_new:-0} norsk=${g_off:-0}); empty-region skip not exercised"
    elif [ -z "$sk_new" ]; then
        ck 1 "$jname" "empty-region skip: the scan ran but reported no share"
    elif [ "$sk_off" != 0 ]; then
        ck 1 "$jname" "empty-region skip: still fired with the skip OFF"
    elif [ "$sk_why" = 0 ]; then
        ck 1 "$jname" "empty-region skip: the OFF arm never reported the hook (so it may not have run with it)"
    else
        sk_n=${sk_new%% *}
        if [ "$sk_n" -gt 0 ]; then
            nskip=$((nskip + 1))
            ck 0 "$jname" "empty-region skip FIRED: $(echo "$sk_new" | awk '{print $1" of "$2" regions ("$3"%)"}')"
        else
            ck 0 "$jname" "empty-region skip reported 0 of $(echo "$sk_new" | awk '{print $2}') regions (nothing empty here)"
        fi
    fi

    # ---- 4. the overflow kernel did real work, identically in ALL arms ---
    # norsk included: the record-scan early-out must not change what
    # k_apply_ovf_dense does either.
    o_new=$(sed -n 's/.*dense fallback: \([0-9][0-9]*\) block.*/\1/p' \
            "$TMP/$jname.new.log" | tail -1)
    o_base=$(sed -n 's/.*dense fallback: \([0-9][0-9]*\) block.*/\1/p' \
             "$TMP/$jname.base.log" | tail -1)
    o_norsk=$(sed -n 's/.*dense fallback: \([0-9][0-9]*\) block.*/\1/p' \
              "$TMP/$jname.norsk.log" | tail -1)
    if [ -n "$o_new" ] && [ -n "$o_base" ] && [ -n "$o_norsk" ]; then
        if [ "$o_new" != "$o_base" ] || [ "$o_new" != "$o_norsk" ]; then
            ck 1 "$jname" "dense fallback blocks differ: new=$o_new base=$o_base norsk=$o_norsk"
        elif [ "$o_new" -gt 0 ]; then
            novf=$((novf + 1))
            ck 0 "$jname" "dense fallback ran for real: $o_new blocks, same in all three arms"
        fi
    fi

    IFS='
'
done
IFS=$OLDIFS

# ---- the gate's own coverage, so it cannot pass vacuously ----------------
echo
ck $([ "$nran" -gt 0 ] && echo 0 || echo 1) "coverage" \
   "$nran job(s) ran all three arms"
ck $([ "$nnew" -ge 3 ] && echo 0 || echo 1) "coverage" \
   "$nnew job(s) were REAL differentials: row 76 on in one arm, off in the other (the both/none rows compare a run against itself)"
# Only demand a skip where the scan was actually granted: with no grant
# anywhere this would fail for the card, which is the very confusion the
# per-job SKIP above exists to avoid.
if [ "$nrsskip" -ge "$nran" ]; then
    printf 'SKIP   %-16s %s\n' "coverage" \
        "--resieve-scan was granted on no job; the empty-region skip is untested on this card"
else
    ck $([ "$nskip" -gt 0 ] && echo 0 || echo 1) "coverage" \
       "$nskip job(s) actually SKIPPED an empty region (a share of 0% everywhere would mean the early-out never fired)"
fi
ck $([ "$novf" -gt 0 ] && echo 0 || echo 1) "coverage" \
   "$novf job(s) exercised a NON-EMPTY k_apply_ovf_dense (needs snfs301)"

echo
if [ "$fail" = 0 ]; then
    echo "schedcheck: all $nchk checks passed ($nran jobs, all three arms byte-identical$([ "$nrsskip" -gt 0 ] && echo "; $nrsskip job(s) skipped: --resieve-scan not granted"))"
else
    echo "schedcheck: FAILED ($nchk checks run)"
fi
exit $fail
