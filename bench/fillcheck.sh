#!/bin/sh
# fillcheck.sh -- identity gate for --fill-rows, --fill-merge, --fill-skip57,
# --resieve-rows, --fill-gate
# (with --norm-gate) and --q-pipeline.
#
# None of these changes which records the sieve needs. --fill-merge runs the
# row tier and the walk as one launch, a fill-only row cut above --fill-rows,
# on one-slab plans; --fill-skip57 drops positions 5 or 7 divides, which the
# intersection rejects anyway. --fill-rows moves
# the smallest bucketed moduli to a row-banded kernel (same lattice points,
# another order inside each bucket); --fill-gate drops side-0 records only at
# positions side 1 already rejected, which k_intersect_compact discards
# anyway, and --norm-gate, on wherever the fill gate is, skips side 0's norm
# at those positions, so every arm with the gate runs both and `gate3-nonorm`
# is the fill gate alone; --resieve-rows finds the same (survivor, prime)
# pairs in another order; --q-pipeline only moves the next slab's or q's sieve
# under this one's trial division. So every arm must reproduce the old
# configuration's relation file (all of them off) byte for byte. The explicit
# arms run with the pipeline at its default (on, where VRAM allows), `single`
# turns it off, and `concurrent` excludes it.
#
# The jobs cover the shapes the kernels branch on: C143 at I13 (the row tier
# starts at q = I, one region per row) and I14 (two regions per row), c183 I15
# in one slab (the pipeline on a large factor base) and in five slabs (the row
# tier's next-slab handoff, which resieve replays, with each slab issued under
# the previous slab's TD), and c194 I16/J32768 (four slabs by default). One
# exception is legitimate and reported rather than failed: an arm that changes how many
# records are written (the gate, or another --sieve-skip level) can overflow a
# bucket array where the base did not, or fit where it did, and a skipped slab
# changes the relations. Only those arms get the exemption, and only when a
# run of the pair printed OVERFLOW; the row tier writes the same records and
# must match regardless. --fill-concurrent is skipped, not failed, on a job
# whose second bucket array does not fit.
#
# NEEDS A CARD, so this is NOT in `check`.
set -e

BENCH=./bench
[ -x "$BENCH" ] || { echo "fillcheck: no $BENCH -- run make first"; exit 1; }
# --no-slab-calib: bench measures its slab plan on the card at startup
# (slabcal.cuh), so without it the plan -- and every line this gate reads that
# depends on the plan -- would vary with the card, and two arms could even be
# compared across DIFFERENT plans. Probed from --help so a build that predates
# the flag still runs this gate unchanged.
NOCAL=$("$BENCH" --help 2>/dev/null | grep -q -- '--no-slab-calib' && echo --no-slab-calib || true)

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

# name|arguments
JOBS='c143-i13|--poly ../oracle/c143.job --logI 13 --J 8192 --region 13 --maxbits 13 --sq-side 1 --lambda0 1.905 --lambda1 1.94 --qrange 2200000: --nq 300
c143-i14|--poly ../oracle/c143.job --logI 14 --J 4096 --region 13 --maxbits 13 --sq-side 1 --lambda0 1.905 --lambda1 1.94 --qrange 2200000: --nq 300
c183-i15|--poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --qrange 130000000: --nq 30
c183-i15-28|--poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --J 8192 --qrange 130000000: --nq 30
c183-i15-slab|--poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --slab-j 4095 --qrange 130000000: --nq 30
c194-i16|--poly ../oracle/c194.job --fb1 ../oracle/c194.roots1.m16 --logI 16 --J 32768 --qrange 80000023: --nq 10'

# The fill arms state all three fill options, so the fill defaults cannot
# change what they test. They leave --q-pipeline at its default ON on
# purpose, and every arm's output is checked for what it actually got: the
# pipeline granted everywhere except the `single` and `concurrent` arms, and
# then really used -- at least one q issued ahead, and on a slabbed plan at
# least one slab (the band summary's `issued ahead` line). A run that silently
# fell back (VRAM, a changed default) or stopped overlapping slabs fails here
# rather than passing without testing the pipelined path. On a card too small
# for the pipeline on these jobs this gate fails by design; that card cannot
# certify it. `default` is the configuration of record (findings 107-109).
OFF='--fill-rows 0 --no-fill-gate --no-q-pipeline --no-fill-skip57'
ARMS='rows4|--fill-rows 4 --no-fill-merge --no-fill-skip57 --no-resieve-rows --no-fill-gate
rows16|--fill-rows 16 --no-fill-merge --no-fill-skip57 --no-resieve-rows --no-fill-gate
rows16-bands7|--fill-rows 16 --no-fill-merge --no-fill-skip57 --fill-row-bands 7 --no-resieve-rows --no-fill-gate
gate3|--fill-rows 0 --no-fill-skip57 --fill-gate
gate3-nonorm|--fill-rows 0 --no-fill-skip57 --fill-gate --no-norm-gate
gate3-nosparse|--fill-rows 0 --no-fill-skip57 --fill-gate --no-sparse-apply
gate3-spauto|--fill-rows 0 --no-fill-skip57 --fill-gate --sparse-apply
gate3-sp1|--fill-rows 0 --no-fill-skip57 --fill-gate --sparse-apply --sparse-apply-rows 1
gate3-sp2|--fill-rows 0 --no-fill-skip57 --fill-gate --sparse-apply --sparse-apply-rows 2
gate0|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-shift 0
coarse1|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-coarse 1
coarse3|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-coarse 3
coarse5|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-coarse 5
coarse3-shift0|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-shift 0 --fill-gate-coarse 3
coarse3-rows16|--fill-rows 16 --no-fill-merge --no-fill-skip57 --no-resieve-rows --fill-gate --fill-gate-coarse 3
coarse2-s0dyn|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-coarse 2 --fill-s0-dyn
coarse2-nos0dyn|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-gate-coarse 2 --no-fill-s0-dyn
pass2|--fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 2
pass3|--fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 3
pass4|--fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 4
pass7|--fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 7
pass2-gate|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-passes 2
pass3-rows16|--fill-rows 16 --no-fill-merge --no-fill-skip57 --no-resieve-rows --no-fill-gate --fill-passes 3
pass2-nos0dyn|--fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 2 --no-fill-s0-dyn
pass2-merge|--fill-rows 4 --fill-merge --no-fill-skip57 --no-fill-gate --fill-passes 2
pass3-merge|--fill-rows 4 --fill-merge --no-fill-skip57 --no-fill-gate --fill-passes 3
pass2-coarse3|--fill-rows 0 --no-fill-skip57 --fill-gate --fill-passes 2 --fill-gate-coarse 3
pass4-skip1|--sieve-skip 1 --fill-rows 0 --no-fill-skip57 --no-fill-gate --fill-passes 4
rows16-gate3|--fill-rows 16 --no-fill-merge --no-fill-skip57 --no-resieve-rows --fill-gate
rows4-rs|--fill-rows 4 --no-fill-merge --no-fill-skip57 --resieve-rows --no-fill-gate
rows16-rs-gate3|--fill-rows 16 --no-fill-merge --no-fill-skip57 --resieve-rows --fill-gate
merge|--fill-rows 4 --fill-merge --no-fill-skip57 --fill-gate
merge-nogate|--fill-rows 4 --fill-merge --no-fill-skip57 --no-fill-gate
merge32-t64|--fill-rows 4 --fill-merge --fill-merge-cut 32 --fill-threads 64 --no-fill-skip57 --fill-gate
merge-bands7|--fill-rows 4 --fill-merge --fill-row-bands 7 --no-fill-skip57 --fill-gate
merge-rows16|--fill-rows 16 --fill-merge --no-fill-skip57 --fill-gate
skip57|--fill-rows 0 --fill-skip57 --no-fill-gate
skip57-rows|--fill-rows 4 --no-fill-merge --fill-skip57 --fill-gate
merge-skip57|--fill-rows 4 --fill-merge --fill-skip57 --fill-gate
concurrent|--fill-concurrent --fill-rows 4 --no-fill-skip57 --resieve-rows
skip1|--sieve-skip 1 --fill-rows 4 --no-fill-merge --no-fill-skip57 --resieve-rows --fill-gate
single|--no-q-pipeline
default|'

: > "$TMP/ran"
: > "$TMP/skipped"
echo "$JOBS" | while IFS='|' read -r job jargs; do
    miss=""
    prev=""
    set -f
    # shellcheck disable=SC2086
    for tok in $jargs; do
        case "$prev" in
            --poly|--fb1|--fb0) [ -f "$tok" ] || miss="${miss:+$miss, }$tok" ;;
        esac
        prev=$tok
    done
    set +f
    if [ -n "$miss" ]; then
        echo "$job: SKIPPED (missing input: $miss)"
        echo "$job" >> "$TMP/skipped"
        continue
    fi
    echo "$job" >> "$TMP/ran"
    # shellcheck disable=SC2086
    $BENCH --pipeline --cofactor $NOCAL $jargs $OFF --relations "$TMP/$job.base.rel" \
        > "$TMP/$job.base.out" 2>&1 || { echo "FAIL $job base: exit $?"; tail -5 "$TMP/$job.base.out"; exit 1; }
    nbase=$(wc -l < "$TMP/$job.base.rel")
    echo "$job: base $nbase relations"
    echo "$ARMS" | while IFS='|' read -r arm aargs; do
        # shellcheck disable=SC2086
        if ! $BENCH --pipeline --cofactor $NOCAL $jargs $aargs --relations "$TMP/$job.$arm.rel" \
            > "$TMP/$job.$arm.out" 2>&1; then
            if grep -q "needs a second bucket array" "$TMP/$job.$arm.out"; then
                echo "  skip $arm: the second bucket array does not fit"
                continue
            fi
            echo "FAIL $job $arm: nonzero exit"; tail -5 "$TMP/$job.$arm.out"; exit 1
        fi
        # whole tokens: --no-fill-gate must not count as the gate
        case " $aargs " in
            *" --fill-gate "*|*" --sieve-skip "*|*" --fill-skip57 "*) counts=1 ;;
            *) [ "$arm" = default ] && counts=1 || counts=0 ;;
        esac
        # An arm that asks for --fill-passes must PROVE the fill was banded,
        # and one that asks for --fill-gate-coarse that the coarse gate was
        # folded. Both are reported by run_pipeline's banner. Without this an
        # arm whose banding silently did not apply -- too few regions, a gated
        # side, an unslabbed plan -- is byte-identical for the trivial reason
        # that it ran the base configuration, and the gate passes having
        # tested nothing. (PR #13's 81cc11d returned a tidy 0% exactly this
        # way, from its own rmin guard switching it off.)
        #
        # EXEMPTION, stated rather than hidden: banding needs a SLABBED plan
        # (or --fill-merge on a one-slab plan) and at least as many regions as
        # passes, so a one-slab non-merge job legitimately runs one pass. Such
        # an arm is skipped, not failed -- but it is skipped LOUDLY, so a run
        # where every arm was exempt cannot be mistaken for a run where every
        # arm passed.
        #
        # The pattern below matches ONLY the line the launch path prints when
        # it really bands ("--fill-passes: side N ..."). It must never be
        # loosened to the banner's "--fill-passes requested: ..." line: the
        # banner is printed from cfg->fill_passes alone, so it also appears
        # when the launch loops clamp np to 1 for want of regions, and when a
        # gated side-0 fill runs unbanded in k_fill_s0_dyn. Grepping the banner
        # is how this check was briefly able to certify an arm that banded
        # nothing at all.
        case " $aargs " in
            *" --fill-passes "*)
                if grep -q -- "--fill-passes: side " "$TMP/$job.$arm.out"; then
                    :
                elif grep -q "j-slabbing: [0-9]* slabs" "$TMP/$job.$arm.out"; then
                    # A slabbed plan whose every side ran one launch. Either
                    # too few regions for the pass count, or every side took
                    # the unbanded k_fill_s0_dyn path -- both mean this arm
                    # measured the base configuration.
                    echo "  FAIL $arm: asked for --fill-passes on a SLABBED plan and no side banded"
                    exit 1
                else
                    echo "  exempt $arm: one-slab non-merge plan cannot band; not a test of --fill-passes"
                fi ;;
        esac
        case " $aargs " in
            *" --fill-gate-coarse "*)
                if ! grep -q -- "--fill-gate-coarse: probed first" "$TMP/$job.$arm.out"; then
                    echo "  FAIL $arm: asked for --fill-gate-coarse and no coarse gate was folded"
                    exit 1
                fi ;;
        esac
        # An arm that asks for the merge on a one-slab job must have had it:
        # a fall back to two launches would pass without testing k_fill_merged.
        case " $aargs " in
            *" --fill-merge "*)
                if ! grep -q "j-slabbing: [0-9]* slabs" "$TMP/$job.$arm.out" &&
                   ! grep -q -- "--fill-merge: .*one launch" "$TMP/$job.$arm.out"; then
                    echo "  FAIL $arm: asked for --fill-merge on a one-slab plan, and did not run as one launch"
                    exit 1
                fi ;;
        esac
        want=1
        case "$arm" in single|concurrent) want=0 ;; esac
        if grep -q -- "--q-pipeline: " "$TMP/$job.$arm.out" &&
           ! grep -q "staying single-queued" "$TMP/$job.$arm.out"; then got=1; else got=0; fi
        if [ $got -ne $want ]; then
            echo "  FAIL $arm: q-pipeline $([ $got -eq 1 ] && echo granted || echo not granted), expected $([ $want -eq 1 ] && echo granted || echo single-queued)"
            grep -h "q-pipeline:" "$TMP/$job.$arm.out"
            exit 1
        fi
        if [ $want -eq 1 ]; then
            ah=$(grep -h "issued ahead (--q-pipeline)" "$TMP/$job.$arm.out")
            nsl=$(echo "$ah" | grep -oE '[0-9]+ slab' | grep -oE '[0-9]+')
            nqa=$(echo "$ah" | grep -oE '[0-9]+ q$' | grep -oE '[0-9]+')
            if [ "${nqa:-0}" -eq 0 ]; then
                echo "  FAIL $arm: the pipeline was granted but no q was issued ahead ($ah)"
                exit 1
            fi
            if grep -q "j-slabbing: [0-9]* slabs" "$TMP/$job.$arm.out" &&
               [ "${nsl:-0}" -eq 0 ]; then
                echo "  FAIL $arm: slabbed plan, but no slab was issued ahead ($ah)"
                exit 1
            fi
        fi
        if cmp -s "$TMP/$job.base.rel" "$TMP/$job.$arm.rel"; then
            echo "  ok   $arm"
        elif [ $counts -eq 1 ] && grep -q OVERFLOW "$TMP/$job.base.out" "$TMP/$job.$arm.out"; then
            echo "  NOTE $arm differs, and a run of the pair overflowed a bucket array:"
            grep -h OVERFLOW "$TMP/$job.base.out" "$TMP/$job.$arm.out" | head -3
        else
            echo "  FAIL $arm: $(wc -l < "$TMP/$job.$arm.rel") relations, not byte-identical"
            exit 1
        fi
    done || exit 1
done || fail=1

nran=$(wc -l < "$TMP/ran" | tr -d ' ')
nskip=$(wc -l < "$TMP/skipped" | tr -d ' ')
if [ "$fail" -ne 0 ]; then
    echo "fillcheck: FAILED"
elif [ "$nran" -eq 0 ]; then
    echo "fillcheck: FAILED (no jobs ran; $nskip skipped)"
    fail=1
elif [ "$nskip" -gt 0 ]; then
    sklist=$(tr '\n' ' ' < "$TMP/skipped" | sed 's/ $//')
    echo "fillcheck: $nran jobs byte-identical, $nskip SKIPPED ($sklist)"
else
    echo "fillcheck: all arms byte-identical ($nran jobs)"
fi
exit $fail
