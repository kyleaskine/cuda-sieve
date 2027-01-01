#!/bin/sh
# Golden test for the cofactor path, on the parity special-q q = 120000053.
#
# Every case pins an exact relation count rather than a range. The bugs this
# guards against -- a method switch that never takes effect, a factor base
# missing p = 2, a parser dropping its last record, a bound that truncates a
# factor -- all present as a *plausible* smaller number, never as a crash, so
# only an exact expectation catches them.
#
# las finds 37 relations at this q; 7 of them need no cofactorisation.
set -e

FB=../oracle/c183.fb1
POLY=../oracle/c183.poly
# Two words on purpose: the parser takes `--qrange VALUE`, not `--qrange=VALUE`,
# and the latter hits the unknown-option branch. Used unquoted so it splits.
Q="--qrange 120000053:120000053"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0

# The relation-count cases pin the survivor bound EXPLICITLY, to the values the
# derivation produced before it stopped importing lambda conventions. They are
# here to test the cofactoriser -- a method that silently falls back, a factor
# base missing p = 2, a truncated parse -- and that job is only done if the
# count is held still by everything else. Letting the allowance policy move
# these numbers would mean re-baselining 37 every time the policy is tuned, and
# a re-baselined golden number stops catching the bugs it was written for.
#
# The policy itself is pinned separately, in its own case below.
PIN="--allowance 101.6 --allowance0 68.1"
# --no-slab-calib: bench measures its slab plan on the card at startup
# (slabcal.cuh), so without it the plan -- and every line this gate reads that
# depends on the plan -- would vary with the card. Probed from --help so a
# build that predates the flag still runs this gate unchanged.
NOCAL=$(./bench --help 2>/dev/null | grep -q -- '--no-slab-calib' && echo --no-slab-calib || true)
run() { ./bench --pipeline $NOCAL --cadofb $FB --poly $POLY --qrange 120000053:120000053 $PIN "$@" 2>&1; }

expect_rel() {   # name expected <bench args...>
    name=$1; want=$2; shift 2
    got=$(run "$@" --relations $TMP/r.txt | grep 'total relations' | tail -1 | awk '{print $NF}')
    if [ "$got" = "$want" ]; then
        printf 'PASS   %-34s %s relations\n' "$name" "$got"
    else
        printf 'FAIL   %-34s expected %s, got %s\n' "$name" "$want" "$got"
        fail=1
    fi
}

expect_refused() {  # name <bench args...>
    name=$1; shift
    if ./bench --pipeline $NOCAL --cadofb $FB --poly $POLY --qrange 120000053:120000053 \
               "$@" --relations $TMP/r.txt >$TMP/o 2>&1; then
        printf 'FAIL   %-34s accepted, should have been refused\n' "$name"; fail=1
    else
        printf 'PASS   %-34s refused\n' "$name"
    fi
}

echo
echo "[cofactor] golden test, q = 120000053"

expect_rel "trial division only"            7
# --cof-rho on every case that names rho. Since 2026-08-19 the method is chosen
# per side and this job's algebraic side is 3LP, so without the flag these run
# ECM there -- a rho regression would leave the pinned count intact and the
# suite green, which is the opposite of what a golden case is for.
expect_rel "rho, inline queue"             37 --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536
expect_rel "ECM, inline queue"             37 --cofactor --cof-ecm --ecm-b1 2000 --ecm-curves 48
# --cof-chunk, both methods. WITHOUT these the multi-launch path is untested by
# this entire suite: one q queues ~2000 records against an auto floor of
# blocks*threads (73,728 on a 5070, 196,608 on a 4090), so `step` collapses to
# a single slice and every case above runs the pre-chunking code path. 256
# forces ~8 launches per round, so a wrong slice bound, a record dropped at a
# boundary, or an off-by-one in k_cofac's `hi` shows up as a changed count here
# rather than only on a slow volunteer card. The expectation is the SAME 37:
# chunking splits the record list and cannot change a result, which is the
# entire claim the flag rests on.
expect_rel "rho, chunked launches"         37 --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536 --cof-chunk 256
expect_rel "ECM, chunked launches"         37 --cofactor --cof-ecm --ecm-b1 2000 --ecm-curves 48 --cof-chunk 256
expect_refused "chunk below one block"     --cofactor --cof-rho --cof-chunk 1
# --cof-rounds 2 and --ecm-b1 500 pinned: the default became 4 on 2026-08-19,
# and PRAC stage 1 (finding 168) visits intermediate multiple 107 inside
# PRAC(431) at B1=1000, catching the 107^2 | #E bonus split on round 1 without
# stage 2. At B1=500 stage 1 alone finds 36 and stage 2 (B2=10000) lifts it to
# 37, keeping the control testing stage 2 itself.
expect_rel "ECM stage 2 control, disabled" 36 --cofactor --cof-ecm --cof-rounds 2 --ecm-b1 500 --ecm-b2 0 --ecm-curves 16
expect_rel "ECM stage 2, inline queue"     37 --cofactor --cof-ecm --cof-rounds 2 --ecm-b1 500 --ecm-b2 10000 --ecm-curves 16
# The method switch must actually REACH the queue. B1 = 2 with one curve can
# split essentially nothing, so this must fall back to the trial-division count;
# 37 here would mean rho ran despite --cof-ecm, which is exactly the defect the
# review found (the queue's ECM fields were left at their memset zero).
expect_rel "ECM honoured, not silently rho"  7 --cofactor --cof-ecm --ecm-b1 2 --ecm-curves 1
expect_refused "zero ECM curves"               --cofactor --cof-ecm --ecm-curves 0
# B2 is DERIVED (30*B1) when --ecm-b2 is absent, so --ecm-b1 alone now runs
# stage 2 where it used to run stage 1 only. Deliberate, and pinned here
# because it silently changes the cost and yield of any script passing B1 alone.
# --ecm-b1 sets both sides, so both plans say so (one line per side).
got=$(run --cofactor --cof-ecm --ecm-b1 2000 --relations $TMP/b2d.txt \
      | grep -c 'ECM B1 = 2000, .*B2 = 60000' || true)
if [ "$got" = "2" ]; then
    printf 'PASS   %-34s B2 = 30*B1\n' "B2 derived from B1"
else
    printf 'FAIL   %-34s no derived B2 line\n' "B2 derived from B1"; fail=1
fi
# ...and a B1 near the top of its own documented range must not self-refuse by
# deriving a B2 past the B2 ceiling. --ecm-b1 accepts up to 1000000.
if run --cofactor --cof-ecm --ecm-b1 400000 --nq 1 --relations $TMP/b1hi.txt \
   >/dev/null 2>&1; then
    printf 'PASS   %-34s accepted\n' "large B1 with derived B2"
else
    printf 'FAIL   %-34s refused itself\n' "large B1 with derived B2"; fail=1
fi
# --ecm-b2 without --cof-ecm is NO LONGER an error: since 2026-08-19 the method
# is chosen per side, and this job's algebraic side is 3LP, so ECM is selected
# automatically and the flag is live. Forcing rho is what makes it a no-op.
expect_refused "stage 2 with rho forced"        --cofactor --cof-rho --ecm-b2 10000
expect_refused "stage 2 below B1"               --cofactor --cof-ecm --ecm-b1 1000 --ecm-b2 1000

# ---- job-file parameters -------------------------------------------------
# ../oracle/input.job is the SAME polynomial as c183.poly, plus the sieve keys.
# So the two must agree once the one thing that differs -- the lambdas, which
# c183.poly does not carry -- is stated explicitly on both.
#
# The counts are compared to EACH OTHER rather than pinned, deliberately. What
# is being tested is that reading the job file changes nothing it should not;
# pinning a number here would also pin the derived allowance, which is a
# separate thing with its own case above.
JOB=../oracle/input.job
# `|| true` on every grep -c: it exits 1 when the count is 0, and `set -e` at
# the top of this script turns that into an abort partway through the suite
# rather than a FAIL line. That cost a confusing debugging round once.
got=$(./bench --pipeline $NOCAL --cadofb $FB --poly $JOB $Q --relations $TMP/j.txt 2>&1 \
      | grep -c 'job file: rlim 67100000, alim 134200000, lpbr 31, lpba 32, mfbr 60, mfba 92' || true)
if [ "$got" = "1" ]; then
    printf 'PASS   %-34s all six keys\n' "job file parsed"
else
    printf 'FAIL   %-34s banner line not found\n' "job file parsed"; fail=1
fi

# The job file's lambda is REPORTED and NOT APPLIED. Two things to pin: that
# the GGNFS-unit conversion is still right (3.5 * log2(134200000) = 94.5 bits,
# not the 112 a CADO reading would give), and that the number does not reach
# the survivor bound -- it is calibrated to GGNFS's gate, which is measurably
# tighter than ours at the same nominal bits.
# `|| true` for the same reason as the greps: a bare command substitution under
# `set -e` takes bench's exit status, so a failing case would abort the suite
# instead of printing FAIL and continuing.
out=$(./bench --pipeline $NOCAL --cadofb $FB --poly $JOB $Q --relations $TMP/j.txt 2>&1 || true)
got=$(printf '%s' "$out" | grep -c 'alambda 3.5 -> 94.5[0-9]* bits (side 1), reported only' || true)
if [ "$got" = "1" ]; then
    printf 'PASS   %-34s 3.5 -> 94.5 bits, reported not applied\n' "GGNFS lambda conversion"
else
    printf 'FAIL   %-34s wrong or missing conversion\n' "GGNFS lambda conversion"; fail=1
fi
# ...and the allowance actually in force is the DERIVED one, not 94.50.
got=$(printf '%s' "$out" | grep -c 'side 1 log2(maxnorm)=.* allowance=94.50' || true)
if [ "$got" = "0" ]; then
    printf 'PASS   %-34s job lambda did not reach the bound\n' "lambda not applied"
else
    printf 'FAIL   %-34s job lambda leaked into the allowance\n' "lambda not applied"; fail=1
fi

# Explicit flags outrank the job file. With both allowances stated, the job
# file and the bare poly must produce the identical relation set.
a=$(run --cofactor --cof-rounds 2 --cof-budget 65536 --allowance 112 --allowance0 68.1 --relations $TMP/p1.txt | grep 'total relations' | tail -1 | awk '{print $NF}')
b=$(./bench --pipeline --cadofb $FB --poly $JOB --qrange 120000053:120000053 \
        --cofactor --cof-rounds 2 --cof-budget 65536 --allowance 112 --allowance0 68.1 \
        --relations $TMP/p2.txt 2>&1 | grep 'total relations' | tail -1 | awk '{print $NF}')
if [ -n "$a" ] && [ "$a" = "$b" ] && cmp -s $TMP/p1.txt $TMP/p2.txt; then
    printf 'PASS   %-34s %s each, byte-identical\n' "explicit flags outrank job file" "$a"
else
    printf 'FAIL   %-34s poly %s vs job %s\n' "explicit flags outrank job file" "$a" "$b"; fail=1
fi

# ---- cofactor width -------------------------------------------------------
# Side 0 is 3 limbs like side 1, so an SNFS job with mfbr 88 on the rational
# side is representable. 97 is not, and 96 against lpb0 31 asks for 4 parts,
# which mz_split's stack cannot hold -- it would present as CF_OVERFLOW on the
# records needing it, i.e. a silent partial yield loss, so it is refused.
expect_refused "side-0 mfb above 3 limbs"     --cofactor --mfb0 97
expect_refused "side-0 4LP refused"           --cofactor --mfb0 96 --lpb0 31
expect_refused "side-1 4LP refused"           --cofactor --mfb 96 --lpb 24
# $PIN so this measures the cofactor WIDTH and not the allowance policy: with
# --mfb0 88 and no pin, the derived allowance0 follows mfb to 89.5 bits and the
# case would be exercising the survivor bound instead of the thing it is named
# for.
if ./bench --pipeline --cadofb $FB --poly $POLY $Q $PIN --cofactor --mfb0 88 --lpb0 31 \
           --relations $TMP/w.txt >$TMP/o 2>&1; then
    printf 'PASS   %-34s accepted\n' "side-0 3LP width (mfb0 88)"
else
    printf 'FAIL   %-34s refused, should be legal\n' "side-0 3LP width (mfb0 88)"; fail=1
fi

expect_refused "sq-side out of range"         --cofactor --sq-side 2

# ---- small-sieve tier cuts ------------------------------------------------
# --ss-block-cut and --ss-warp-cut only move entries between the small sieve's
# tiers (RESULTS finding 146), so the extremes must give the defaults'
# relations byte for byte. The refusals guard the packing -- block-tier fields
# hold m <= 128 in 8 bits, warp-tier ones m <= 32768 in 16 -- and the resolved
# pair: a warp cut at or below the block cut, default or not, is refused.
TC="--cofactor --cof-rho --cof-rounds 2 --cof-budget 65536"
run $TC --relations $TMP/t0.txt >/dev/null || true
for cuts in "33 34" "128 32768"; do
    set -- $cuts
    rm -f $TMP/t1.txt $TMP/t1.txt.*
    if run $TC --ss-block-cut $1 --ss-warp-cut $2 --relations $TMP/t1.txt >/dev/null &&
       [ -s $TMP/t0.txt ] && cmp -s $TMP/t0.txt $TMP/t1.txt; then
        printf 'PASS   %-34s byte-identical\n' "tier cuts $1/$2"
    else
        printf 'FAIL   %-34s relations differ from the defaults\n' "tier cuts $1/$2"; fail=1
    fi
done
expect_refused "block cut below 33"           --ss-block-cut 32
expect_refused "block cut above 128"          --ss-block-cut 129
expect_refused "warp cut above 32768"         --ss-warp-cut 32769
expect_refused "warp cut at the block cut"    --ss-block-cut 64 --ss-warp-cut 64
expect_refused "warp cut at the default block" --ss-warp-cut 36
expect_refused "tier cuts with no small sieve" --no-smallsieve --ss-block-cut 40

# ---- fill: one launch, and the gcd skip on 5 and 7 ------------------------
# --fill-merge changes how the fill is launched and --fill-skip57 drops only
# positions k_intersect_compact rejects, so neither may change a relation
# (RESULTS findings 148, 150). A cut and block that are not the defaults go
# through the block interleave differently: it once lost the last row block.
FC="--cofactor --cof-rho --cof-rounds 2 --cof-budget 65536"
run $FC --no-fill-merge --no-fill-skip57 --relations $TMP/f0.txt >/dev/null || true
for arm in "--fill-merge" "--fill-merge --fill-merge-cut 32 --fill-threads 64" \
           "--fill-merge --fill-merge-cut 5 --fill-threads 256" "--fill-skip57" \
           "--fill-merge --fill-skip57"; do
    rm -f $TMP/f1.txt $TMP/f1.txt.*
    name=$(echo "$arm" | sed 's/--fill-//g; s/--//g' | cut -c1-34)
    if ! run $FC $arm --relations $TMP/f1.txt >$TMP/fo; then
        printf 'FAIL   %-34s exited nonzero\n' "$name"; fail=1
    elif ! { [ -s $TMP/f0.txt ] && cmp -s $TMP/f0.txt $TMP/f1.txt; }; then
        printf 'FAIL   %-34s relations differ\n' "$name"; fail=1
    else
        # An arm that fell back to two launches would pass without testing this
        case "$arm" in
            --fill-merge*) if grep -q -- '--fill-merge: .*one launch' $TMP/fo; then
                               printf 'PASS   %-34s byte-identical\n' "$name"
                           else
                               printf 'FAIL   %-34s did not run as one launch\n' "$name"; fail=1
                           fi ;;
            *) printf 'PASS   %-34s byte-identical\n' "$name" ;;
        esac
    fi
done
expect_refused "merge cut with the merge off" --no-fill-merge --fill-merge-cut 8
expect_refused "merge with no row tier"       --fill-rows 0 --fill-merge
expect_refused "merge cut out of range"       --fill-merge-cut 257
expect_refused "merge with concurrent fill"   --fill-concurrent --fill-merge
expect_refused "skip57 without skip level 2"  --sieve-skip 1 --fill-skip57
expect_refused "fill threads under a warp"    --fill-threads 16
expect_refused "fill threads, a partial warp" --fill-threads 48

# ---- survivor allowance policy -------------------------------------------
# The DERIVED default (mfb + ~1.5 bits, from our own quantisation) is tighter
# than the old CADO-rule value, and on this single q that costs one relation:
# 36 rather than the 37 the pinned cases above get. That is a deliberate trade,
# measured over a real band rather than this one q -- c183, 120 special-q:
#
#     allowance0 61.5 (mfb+1.5)   82,969 survivors/q   46.48 rel/q
#     allowance0 68.1 (mfb+8.1)  143,760 survivors/q   46.57 rel/q
#
# 42% of the trial-division input for 0.19% of the relations. The single-q
# figure of 1-in-37 is an unlucky sample, not the rate.
#
# Pinned so that a change to the allowance policy has to be deliberate: if this
# moves, the derivation moved, and the band measurement above needs redoing.
got=$(./bench --pipeline --cadofb $FB --poly $POLY $Q --cofactor --cof-rounds 2 \
      --cof-budget 65536 --relations $TMP/pol.txt 2>&1 \
      | grep 'total relations' | tail -1 | awk '{print $NF}')
if [ "$got" = "36" ]; then
    printf 'PASS   %-34s 36 relations\n' "derived allowance policy"
else
    printf 'FAIL   %-34s expected 36, got %s\n' "derived allowance policy" "$got"; fail=1
fi

# ---- large primes above 2^32 ----------------------------------------------
# lpb 33 is a REAL configuration, not an edge: an NFS@Home C194 asks for
# lpba 33 with mfba 95. Split factors, unsplit prime residuals, the emitter and
# the reconstruction gate are all 64-bit, so the limit is the 64-bit word and
# nothing below it.
expect_refused "lpb above the 64-bit word"    --cofactor --lpb 65
# --lpb 65 is rejected by the ARGUMENT PARSER, which is not the check that
# matters. resolve_and_check_cofactor_config() exists for the values that arrive from a
# .job FILE, where nothing range-checks them -- its own comment says so. That
# branch needs a job file to reach it.
{ cat $POLY; printf 'rlim: 134200000\nalim: 134200000\nlpbr: 31\nlpba: 65\nmfbr: 60\nmfba: 92\n'; } > $TMP/lpb65.job
if ./bench --pipeline --cadofb $FB --poly $TMP/lpb65.job $Q --cofactor \
           --relations $TMP/r.txt >$TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "job-file lpba above 64"; fail=1
else
    printf 'PASS   %-34s refused\n' "job-file lpba above 64"
fi
# The positive half, and it is the one that matters: refusal cases alone would
# still pass with the whole 64-bit path broken. Pinned on an exact count AND on
# a factor actually exceeding 2^32 -- without the second assertion this case
# would silently stop exercising the widening if the gate or the job ever
# moved. Through `run`, so it carries $PIN like every other count-pinned case:
# 59 has to be a function of the widening, not of the allowance policy.
# --cof-rho: this case pins a count, and at lpb 33 / mfb 92 the automatic
# method would pick ECM (3 parts), which finds 60 rather than rho's 59. Both
# are correct -- ECM is a strict superset here (finding 70) -- but a golden
# count has to name its method or it moves the next time a default does.
got=$(run --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536 --lpb 33 \
          --relations $TMP/l33.txt | grep 'total relations' | tail -1 | awk '{print $NF}')
# length > 8 hex digits is the whole test: any 8-digit value is below 2^32 by
# definition. `|| echo 0` because a failed run above leaves no file, and a bare
# command substitution would take `set -e` down with it before the FAIL prints.
big=$(awk -F: '!/^#/ && NF>=3 {
          n = split($2","$3, f, ",");
          for (i = 1; i <= n; i++) if (length(f[i]) > 8) c++
      } END {print c+0}' $TMP/l33.txt 2>/dev/null || echo 0)
if [ "$got" = "59" ] && [ "$big" -gt 0 ] && \
   ./bench --check-relations $TMP/l33.txt --poly $POLY --lpb 33 --lpb0 31 2>&1 \
   | grep -q 'PASS'; then
    printf 'PASS   %-34s 59 relations, %s factors > 2^32, all reconstruct\n' \
           "lpb 33 emits and verifies" "$big"
else
    printf 'FAIL   %-34s expected 59 relations with >2^32 factors, got %s / %s\n' \
           "lpb 33 emits and verifies" "$got" "$big"; fail=1
fi
# The gate's lpb bound must be load-bearing, not decorative: the same file read
# back at lpb 32 has to be REFUSED, or "verifies at lpb 33" proves nothing.
if ./bench --check-relations $TMP/l33.txt --poly $POLY --lpb 32 --lpb0 31 2>&1 \
   | grep -q 'FAIL'; then
    printf 'PASS   %-34s same file refused at lpb 32\n' "lpb bound is enforced"
else
    printf 'FAIL   %-34s lpb 32 accepted a 33-bit factor\n' "lpb bound is enforced"; fail=1
fi

# ---- automatic METHOD and ECM effort --------------------------------------
# ECM on every side since finding 125 (it was rho for a 2LP side until then).
# This job is mfbr 60 / lpbr 31 (2 parts) and mfba 92 / lpba 32 (3 parts), the
# mixed shape a real job has. Each side gets its own plan (finding 126): 2LP at
# lpb 31 is B1 140, 3LP at lpb 32 is B1 280; B2 = 30*B1, 8 curves. The abort
# rule is on for the 3LP side only, after round 2 by default.
out=$(run --cofactor --relations $TMP/m.txt || true)
got=$(printf '%s\n' "$out" | grep -c 'cofactor method: side 0 ECM, side 1 ECM' || true)
e0=$(printf '%s\n' "$out" | grep -c 'side 0 ECM B1 = 140, .* B2 = 4200 .* 8 curves per round' || true)
e1=$(printf '%s\n' "$out" | grep -c 'side 1 ECM B1 = 280, .* B2 = 8400 .* 8 curves per round' || true)
ab=$(printf '%s\n' "$out" | grep -c 'cofactor abort: side 1 .* after round 2' || true)
ab0=$(printf '%s\n' "$out" | grep -c 'cofactor abort: side 0' || true)
if [ "$got" = "1" ] && [ "$e0" = "1" ] && [ "$e1" = "1" ] && [ "$ab" = "1" ] && [ "$ab0" = "0" ]; then
    printf 'PASS   %-34s ECM/ECM, B1 140 / 280, abort side 1\n' "auto method and effort, mixed"
else
    printf 'FAIL   %-34s method=%s side0=%s side1=%s abort1=%s abort0=%s\n' \
           "auto method and effort, mixed" "$got" "$e0" "$e1" "$ab" "$ab0"; fail=1
fi
# Both sides 2LP (mfba 64 / lpba 32): the 2LP ladder on each, and no abort.
out=$(run --cofactor --mfb 64 --relations $TMP/m.txt || true)
e0=$(printf '%s\n' "$out" | grep -c 'side 0 ECM B1 = 140, .* B2 = 4200 .* 8 curves per round' || true)
e1=$(printf '%s\n' "$out" | grep -c 'side 1 ECM B1 = 200, .* B2 = 6000 .* 8 curves per round' || true)
ab=$(printf '%s\n' "$out" | grep -c 'cofactor abort:' || true)
if [ "$e0" = "1" ] && [ "$e1" = "1" ] && [ "$ab" = "0" ]; then
    printf 'PASS   %-34s B1 140 / 200, no abort\n' "auto effort, 2LP both sides"
else
    printf 'FAIL   %-34s side0=%s side1=%s abort=%s\n' "auto effort, 2LP both sides" \
           "$e0" "$e1" "$ab"; fail=1
fi
# One side's flag reaches that side only.
out=$(run --cofactor --ecm-b1-0 100 --ecm-b2-1 9000 --relations $TMP/m.txt || true)
e0=$(printf '%s\n' "$out" | grep -c 'side 0 ECM B1 = 100, .* B2 = 3000 ' || true)
e1=$(printf '%s\n' "$out" | grep -c 'side 1 ECM B1 = 280, .* B2 = 9000 ' || true)
if [ "$e0" = "1" ] && [ "$e1" = "1" ]; then
    printf 'PASS   %-34s side 0 B1, side 1 B2\n' "per-side --ecm-b1-0 / --ecm-b2-1"
else
    printf 'FAIL   %-34s side0=%s side1=%s\n' "per-side --ecm-b1-0 / --ecm-b2-1" "$e0" "$e1"; fail=1
fi
# Each side's plan must reach that side's KERNEL, not just its banner: a B1 of
# 2 on one side splits almost nothing there, so the count falls to what that
# side needed no split for -- and a plan wired to the wrong side would leave
# all 37. The two counts differ, so a swap is caught as well.
expect_rel "side 1 plan reaches side 1"     10 --cofactor --ecm-b1-1 2
expect_rel "side 0 plan reaches side 0"     17 --cofactor --ecm-b1-0 2
# The abort rule. At or beyond the round count it never fires, so it must be
# byte-identical to off. Earlier it can only DROP records -- a record that is
# run sees the same sigmas whatever else was selected -- so its relations must
# be a subset of the rule-off run's, and on a plan weak enough that late rounds
# matter it must drop some: B1 70 x 2 curves on the 3LP side over 8 rounds,
# where off finds 23 (was 24 under D=30, whose v=59 giant step caught a bonus
# 59^2 | #E curve that D=60's vmax=35 does not visit; finding 168) and after
# round 1 finds 13, abandoning 1,507 records (was 1,506).
WEAK="--cofactor --ecm-b1-1 70 --ecm-curves 2 --cof-rounds 8"
run $WEAK --cof-abort 0 --relations $TMP/ab0.txt >/dev/null || true
run $WEAK --cof-abort 8 --relations $TMP/ab8.txt >/dev/null || true
out=$(run $WEAK --cof-abort 1 --relations $TMP/ab1.txt || true)
if [ -s $TMP/ab0.txt ] && cmp -s $TMP/ab0.txt $TMP/ab8.txt; then
    printf 'PASS   %-34s identical to off\n' "--cof-abort at the round count"
else
    printf 'FAIL   %-34s differs from --cof-abort 0\n' "--cof-abort at the round count"; fail=1
fi
# Guarded: under set -e a sort of a file a refused run never wrote would end
# the suite here with no FAIL line.
n0=$(wc -l < $TMP/ab0.txt 2>/dev/null || echo 0)
n1=$(wc -l < $TMP/ab1.txt 2>/dev/null || echo 0)
extra=missing
if [ -s $TMP/ab0.txt ] && [ -s $TMP/ab1.txt ]; then
    sort $TMP/ab0.txt > $TMP/ab0.s; sort $TMP/ab1.txt > $TMP/ab1.s
    extra=$(comm -23 $TMP/ab1.s $TMP/ab0.s | wc -l)
fi
abn=$(printf '%s\n' "$out" | grep -c 'left by the abort rule *1507 ' || true)
if [ "$n0" = "23" ] && [ "$n1" = "13" ] && [ "$extra" = "0" ] && [ "$abn" = "1" ]; then
    printf 'PASS   %-34s 13 of 23, a subset, 1507 abandoned\n' "--cof-abort 1 drops, and only drops"
else
    printf 'FAIL   %-34s off=%s abort1=%s not-in-off=%s abandoned-line=%s\n' \
           "--cof-abort 1 drops, and only drops" "$n0" "$n1" "$extra" "$abn"; fail=1
fi
# Nothing to apply it to: refused, as --ecm-b2 is under rho. 0 stays legal.
expect_refused "abort rule on a 2LP-only job"   --cofactor --mfb 64 --cof-abort 2
expect_rel "--cof-abort 0 on a 2LP-only job" 23 --cofactor --mfb 64 --cof-abort 0
expect_refused "abort rule out of range"       --cofactor --cof-abort 25
# Forcing must override the automatic choice in both directions.
got=$(run --cofactor --cof-rho --relations $TMP/m.txt | grep -c 'side 0 rho, side 1 rho' || true)
got2=$(run --cofactor --cof-ecm --relations $TMP/m.txt | grep -c 'side 0 ECM, side 1 ECM' || true)
if [ "$got" = "1" ] && [ "$got2" = "1" ]; then
    printf 'PASS   %-34s both directions\n' "--cof-rho / --cof-ecm override"
else
    printf 'FAIL   %-34s rho=%s ecm=%s\n' "--cof-rho / --cof-ecm override" "$got" "$got2"; fail=1
fi

# ---- cofactor WIDTH (3 limbs vs 4) ----------------------------------------
# The width is now a per-side run-time choice: 3 limbs (96 bits) covers this
# job and a C194, 4 limbs (to 127 bits) is what a C208's algebraic mfb needs.
# Which widths a build carries is a compile-time knob (CF_LMAX), and since
# finding 153 the widest width's ARITHMETIC stops short of its storage (the
# 4-limb product needs n < 2^127), so the cases below ask the binary for both
# -- its widest width and the bits that width takes -- rather than assuming,
# and the boundary cases are computed from the answer.
out=$(run --cofactor --cof-rounds 1 --cof-budget 4096 --relations $TMP/w.txt || true)
LMAX=$(printf '%s' "$out" | sed -n 's/.*this build carries [0-9]*\.\.\([0-9]*\).*/\1/p' | head -1)
WBITS=$(printf '%s' "$out" | sed -n 's/.*this build carries [0-9]*\.\.[0-9]*, up to \([0-9]*\) bits.*/\1/p' | head -1)
case "$LMAX" in
    3|4) printf 'PASS   %-34s %s limbs\n' "build reports its widest cofactor" "$LMAX" ;;
    *)   printf 'FAIL   %-34s no width line in the output\n' "build reports its widest cofactor"
         fail=1; LMAX=3 ;;
esac
case "$WBITS" in
    ''|*[!0-9]*) printf 'FAIL   %-34s no "up to N bits" in the width line\n' "build reports its widest bits"
                 fail=1; WBITS=$((32 * LMAX)) ;;
    *)           printf 'PASS   %-34s %s bits\n' "build reports its widest bits" "$WBITS" ;;
esac
expect_refused "mfb above the widest cofactor" --cofactor --mfb $((WBITS + 1))

# The same boundary through a .job file, the path an NFS@Home work unit takes:
# the CLI parser never sees it, so this is resolve_and_check_cofactor_config's
# refusal and nobody else's. lpba 43 keeps the parts rule out of the way
# (ceil(128/43) = 3), so the refusal must carry the WIDTH's reason, which is
# checked by its text and not just by the exit status. mfb = WBITS itself must
# then RUN, at the widest width -- or the boundary is merely somewhere below.
sed -e "s/^lpba:.*/lpba: 43/" -e "s/^mfba:.*/mfba: $((WBITS + 1))/" ../oracle/input.job > $TMP/wide.job
if ./bench --pipeline --cadofb $FB --poly $TMP/wide.job $Q $PIN --cofactor \
           --relations $TMP/wide.txt > $TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "job-file mfb above the widest"; fail=1
elif grep -q "side-1 mfb $((WBITS + 1)): .*cofactor" $TMP/o; then
    printf 'PASS   %-34s refused for the width\n' "job-file mfb above the widest"
else
    printf 'FAIL   %-34s refused, but not for the width\n' "job-file mfb above the widest"; fail=1
fi
sed -e "s/^lpba:.*/lpba: 43/" -e "s/^mfba:.*/mfba: $WBITS/" ../oracle/input.job > $TMP/edge.job
out=$(./bench --pipeline --cadofb $FB --poly $TMP/edge.job $Q $PIN --cofactor --cof-rounds 1 \
              --cof-budget 4096 --relations $TMP/edge.txt 2>&1) && rc=0 || rc=$?
if [ "$rc" = 0 ] && printf '%s' "$out" | grep -q "side 1 $LMAX limbs ($WBITS bits)"; then
    printf 'PASS   %-34s runs at %s limbs\n' "job-file mfb at the widest ($WBITS)" "$LMAX"
else
    printf 'FAIL   %-34s exit %s, or not at %s limbs\n' "job-file mfb at the widest ($WBITS)" "$rc" "$LMAX"; fail=1
fi

if [ "$LMAX" -ge 4 ]; then
    # THE case for the 4-limb work, and the only one that can be run without a
    # C208 in hand: rho and ECM are Montgomery-domain algorithms whose sequence
    # is y <- y^2 + c in the TRUE domain regardless of R = 2^(32L), so widening
    # a side must change the cost and nothing else. Byte-identical output, not
    # an equal count -- an equal count would still pass if the widening
    # reordered or substituted factors. Same argument, and the same evidence,
    # as the 2 -> 3 limb widening of the rational side.
    run --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536 --relations $TMP/w3.txt >/dev/null
    run --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536 --cof-limbs 4 --cof-limbs0 4 \
        --relations $TMP/w4.txt >/dev/null
    if [ -s $TMP/w3.txt ] && cmp -s $TMP/w3.txt $TMP/w4.txt; then
        printf 'PASS   %-34s identical to the 3-limb run\n' "rho at 4 limbs"
    else
        printf 'FAIL   %-34s output differs from the 3-limb run\n' "rho at 4 limbs"; fail=1
    fi
    # 4/3, the asymmetric shape a C208 actually asks for: only the hard side
    # widens. It exercises the mixed instantiation of k_cof_enqueue, which the
    # symmetric case above does not.
    run --cofactor --cof-rho --cof-rounds 2 --cof-budget 65536 --cof-limbs 4 \
        --relations $TMP/w43.txt >/dev/null
    if [ -s $TMP/w43.txt ] && cmp -s $TMP/w3.txt $TMP/w43.txt; then
        printf 'PASS   %-34s identical to the 3-limb run\n' "4/3 split width"
    else
        printf 'FAIL   %-34s output differs from the 3-limb run\n' "4/3 split width"; fail=1
    fi
    run --cofactor --cof-ecm --ecm-b1 1000 --ecm-b2 10000 --ecm-curves 16 \
        --relations $TMP/e3.txt >/dev/null
    run --cofactor --cof-ecm --ecm-b1 1000 --ecm-b2 10000 --ecm-curves 16 \
        --cof-limbs 4 --relations $TMP/e4.txt >/dev/null
    if [ -s $TMP/e3.txt ] && cmp -s $TMP/e3.txt $TMP/e4.txt; then
        printf 'PASS   %-34s identical to the 3-limb run\n' "ECM at 4 limbs"
    else
        printf 'FAIL   %-34s output differs from the 3-limb run\n' "ECM at 4 limbs"; fail=1
    fi

    # The cases above force the width; this one DERIVES it, which is the path
    # every real job takes. `lpb 33, mfb 99` is the smallest shape on this
    # polynomial that genuinely needs 4 limbs -- CF_MAXFAC caps the split at 3
    # parts, so mfb cannot exceed 3*lpb, and at lpb 32 that is exactly the
    # 96 bits 3 limbs already hold. It is the c183 standing in for a C208's
    # asymmetry: side 1 wide, side 0 narrow, chosen by nobody.
    out=$(run --cofactor --cof-rounds 2 --cof-budget 65536 --lpb 33 --mfb 99 \
              --relations $TMP/w99.txt || true)
    got=$(printf '%s' "$out" | grep -c 'side 0 3 limbs (96 bits), side 1 4 limbs (127 bits)' || true)
    n99=$(printf '%s' "$out" | grep 'total relations' | tail -1 | awk '{print $NF}')
    # Not pinned to a number: mfb 99 admits candidates the pinned lpb-33 case
    # (mfb 92) never saw, so the count is a property of the wider gate and not
    # of the width. What must hold is that the width was DERIVED as 4/3, that
    # relations came out, and that every one of them reconstructs its norm --
    # which is the assertion a truncated high limb would fail.
    if [ "$got" = "1" ] && [ "${n99:-0}" -ge 59 ] && \
       ./bench --check-relations $TMP/w99.txt --poly $POLY --lpb 33 --lpb0 31 2>&1 \
       | grep -q 'PASS'; then
        printf 'PASS   %-34s 4/3 derived, %s relations, all reconstruct\n' \
               "lpb 33 / mfb 99 needs 4 limbs" "$n99"
    else
        printf 'FAIL   %-34s width line %s, %s relations\n' \
               "lpb 33 / mfb 99 needs 4 limbs" "$got" "$n99"; fail=1
    fi
    # Mixed-width 3/4-limb ECM (row 69): auto-derived width 4 above must run
    # mixed-width, log its chosen schedule (2-stream co-resident on sm_80+),
    # and match forced uniform 4-limb (--cof-limbs 4) byte for byte.
    cc_maj=$(printf '%s\n' "$out" | awk -F'|' '/^tuned-run:/ { split($2, a, "."); print a[1]; exit }')
    got_mix=$(printf '%s\n' "$out" | grep -c 'cofactor mixed-width: side 1 splits' || true)
    sched_pipe=$(printf '%s\n' "$out" | sed -n 's/.*cofactor mixed-width: side 1 schedule: //p' | head -n 1)
    out_u4=$(run --cofactor --cof-rounds 2 --cof-budget 65536 --lpb 33 --mfb 99 \
                 --cof-limbs 4 --relations $TMP/w99_u4.txt || true)
    got_u4mix=$(printf '%s\n' "$out_u4" | grep -c 'cofactor mixed-width:' || true)
    sched_ok=1
    if [ -z "$sched_pipe" ]; then sched_ok=0; fi
    if [ "${cc_maj:-0}" -ge 8 ] && [ "$sched_pipe" != "2-stream co-resident (3+4 limbs)" ]; then
        sched_ok=0
    fi
    if [ "$got_mix" = "1" ] && [ "$got_u4mix" = "0" ] && [ "$sched_ok" = "1" ] && \
       [ -s $TMP/w99.txt ] && cmp -s $TMP/w99.txt $TMP/w99_u4.txt; then
        printf 'PASS   %-34s %s (%s rels)\n' \
               "mixed-width 3/4-limb pipeline" "$sched_pipe" "$n99"
    else
        printf 'FAIL   %-34s mix=%s u4mix=%s sched="%s" cc=%s cmp mismatch\n' \
               "mixed-width 3/4-limb pipeline" "$got_mix" "$got_u4mix" "$sched_pipe" "${cc_maj:-?}"; fail=1
    fi
    # Standalone --cofac parity at 4 rounds (abort_after=2 < rounds=4): covers
    # cf_run_side, k_cof_part_unpack3's d_iters3 & part unpack, per-outcome
    # work units, and both the co-resident schedule and uniform-4 fallback.
    run --lpb 33 --mfb 99 --candidates $TMP/w99_cand.txt >/dev/null
    sa_mix=$(./bench --cofac $TMP/w99_cand.txt --poly $POLY --lpb 33 --mfb 99 \
                     --cof-rounds 4 --relations $TMP/w99_sa_mix.txt 2>&1 || true)
    sa_u4=$(./bench --cofac $TMP/w99_cand.txt --poly $POLY --lpb 33 --mfb 99 \
                    --cof-limbs 4 --cof-rounds 4 --relations $TMP/w99_sa_u4.txt 2>&1 || true)
    sched_sa=$(printf '%s\n' "$sa_mix" | sed -n 's/.*cofactor mixed-width: algebraic schedule: //p' | head -n 1)
    sa_u4mix=$(printf '%s\n' "$sa_u4" | grep -c 'cofactor mixed-width:' || true)
    printf '%s\n' "$sa_mix" | awk '/^  algebraic: .*abandoned/ { print }
                                   /^  4-limb ECM work units/ { p=1; print; next }
                                   p && /^    / { print; next }
                                   p { p=0 }' > $TMP/w99_wk_mix.txt
    printf '%s\n' "$sa_u4"  | awk '/^  algebraic: .*abandoned/ { print }
                                   /^  4-limb ECM work units/ { p=1; print; next }
                                   p && /^    / { print; next }
                                   p { p=0 }' > $TMP/w99_wk_u4.txt
    sa_sched_ok=1
    if [ -z "$sched_sa" ]; then sa_sched_ok=0; fi
    if [ "${cc_maj:-0}" -ge 8 ] && [ "$sched_sa" != "2-stream co-resident (3+4 limbs)" ]; then
        sa_sched_ok=0
    fi
    if [ "$sa_sched_ok" = "1" ] && [ "$sa_u4mix" = "0" ] && \
       [ -s $TMP/w99_sa_mix.txt ] && cmp -s $TMP/w99_sa_mix.txt $TMP/w99_sa_u4.txt && \
       grep -q 'abandoned' $TMP/w99_wk_mix.txt && \
       grep -q '4-limb ECM work units' $TMP/w99_wk_mix.txt && \
       cmp -s $TMP/w99_wk_mix.txt $TMP/w99_wk_u4.txt; then
        printf 'PASS   %-34s %s (rels+iters+abort identical)\n' \
               "mixed-width 3/4-limb --cofac" "$sched_sa"
    else
        printf 'FAIL   %-34s sched="%s" u4mix=%s rel/work mismatch\n' \
               "mixed-width 3/4-limb --cofac" "$sched_sa" "$sa_u4mix"; fail=1
    fi
    # Co-residency unavailable fallback (--blocks 1 < 2*nsm on every GPU): must
    # skip partitioning and take uniform 4-limb fallback with identical output.
    head -n 200 $TMP/w99_cand.txt > $TMP/w99_sub.txt
    fb_mix=$(./bench --cofac $TMP/w99_sub.txt --poly $POLY --lpb 33 --mfb 99 \
                     --cof-rounds 4 --blocks 1 --relations $TMP/w99_fb_mix.txt 2>&1 || true)
    fb_u4=$(./bench --cofac $TMP/w99_sub.txt --poly $POLY --lpb 33 --mfb 99 \
                    --cof-limbs 4 --cof-rounds 4 --blocks 1 --relations $TMP/w99_fb_u4.txt 2>&1 || true)
    sched_fb=$(printf '%s\n' "$fb_mix" | sed -n 's/.*cofactor mixed-width: algebraic schedule: //p' | head -n 1)
    printf '%s\n' "$fb_mix" | awk '/^  algebraic: .*abandoned/ { print }
                                   /^  4-limb ECM work units/ { p=1; print; next }
                                   p && /^    / { print; next }
                                   p { p=0 }' > $TMP/w99_fb_wk_mix.txt
    printf '%s\n' "$fb_u4"  | awk '/^  algebraic: .*abandoned/ { print }
                                   /^  4-limb ECM work units/ { p=1; print; next }
                                   p && /^    / { print; next }
                                   p { p=0 }' > $TMP/w99_fb_wk_u4.txt
    if [ "$sched_fb" = "uniform 4-limb fallback (co-residency unavailable)" ] && \
       cmp -s $TMP/w99_fb_mix.txt $TMP/w99_fb_u4.txt && \
       [ -s $TMP/w99_fb_wk_mix.txt ] && cmp -s $TMP/w99_fb_wk_mix.txt $TMP/w99_fb_wk_u4.txt; then
        printf 'PASS   %-34s %s\n' \
               "mixed-width uniform-4 fallback" "$sched_fb"
    else
        printf 'FAIL   %-34s sched="%s" mismatch\n' \
               "mixed-width uniform-4 fallback" "$sched_fb"; fail=1
    fi
    # ...and the same shape with the width forced back down must be REFUSED,
    # or "derived 4" above proves only that a default was printed.
    expect_refused "cof-limbs below what mfb needs" --cofactor --lpb 33 --mfb 99 --cof-limbs 3
else
    printf 'SKIP   %-34s build is 3-limb only\n' "4-limb width cases"
fi

# --cof-rho: the budget is validated only when a side runs rho, and since
# finding 125 AUTO runs ECM on both.
expect_refused "zero rho budget"              --cofactor --cof-rho --cof-budget 0
expect_refused "rho rounds overflowing shift" --cofactor --cof-rounds 40
expect_refused "lambda in the typo window"    --cofactor --lambda1 0.01
expect_refused "lambda absurdly large"        --cofactor --lambda1 99
# 0 is the documented "use CADO's automatic" sentinel and must stay legal.
expect_rel     "lambda 0 == automatic"     37 --cofactor --cof-rounds 2 --cof-budget 65536 --lambda1 0

# A factor base missing p = 2 leaves algebraic cofactors even and breaks
# mz_n0inv's odd-modulus contract.  This used to rely on omitting --fb1 and
# thereby selecting the incomplete legacy GGNFS factor base.  Omitted --fb1
# now deliberately means "generate a complete factor base on the GPU", so make
# the broken input explicit: remove the q = 2 rows from the known-good native
# C183 factor base and verify that relation production refuses it.  Powers of 2
# may remain; the invariant being tested is specifically the missing p = 2 row.
grep -v '^2:' "$FB" > "$TMP/no_p2.fb1"
if ./bench --pipeline --fb1 "$TMP/no_p2.fb1" --poly $POLY \
           --qrange 120000053:120000053 --cofactor \
           --relations $TMP/r.txt >$TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted an even-cofactor factor base\n' "even cofactors refused"; fail=1
else
    printf 'PASS   %-34s refused\n' "even cofactors refused"
fi

# Standalone splitter: the candidate file must parse identically with and
# without a trailing newline, and must agree with the inline queue.
run --candidates $TMP/c.txt --relations $TMP/td.txt >/dev/null
head -c -1 $TMP/c.txt > $TMP/c_nonl.txt
a=$(./bench --cofac $TMP/c.txt      --poly $POLY --relations $TMP/s1.txt --cof-rounds 2 --cof-budget 65536 2>&1 | grep 'RELATIONS' | awk '{print $2}')
b=$(./bench --cofac $TMP/c_nonl.txt --poly $POLY --relations $TMP/s2.txt --cof-rounds 2 --cof-budget 65536 2>&1 | grep 'RELATIONS' | awk '{print $2}')
if [ "$a" = "$b" ] && [ "$a" = "30" ]; then
    printf 'PASS   %-34s %s each, terminated and not\n' "unterminated candidate file" "$a"
else
    printf 'FAIL   %-34s expected 30/30, got %s/%s\n' "unterminated candidate file" "$a" "$b"
    fail=1
fi

# The inline queue and the two-pass path must emit the same relation set.
run --cofactor --cof-rounds 2 --cof-budget 65536 --relations $TMP/inline.txt >/dev/null
sort $TMP/inline.txt > $TMP/x
sort $TMP/td.txt $TMP/s1.txt > $TMP/y
if cmp -s $TMP/x $TMP/y; then
    printf 'PASS   %-34s byte-identical\n' "inline == two-pass"
else
    printf 'FAIL   %-34s differ\n' "inline == two-pass"; fail=1
fi

# The candidate RECORDING pass, one warp per candidate against one thread per
# candidate (RESULTS finding 77). What this compares is the FACTOR MULTISET and
# the relation total, not the division order -- an earlier version of this
# comment claimed the byte compare caught a reordering, and it does not:
# td_divide_out consumes the whole power of a prime per call so distinct
# entries commute, and both emitters sort before writing (cf_emit_sorted,
# std::sort). Reversing the ballot walk still passes here, by design and not by
# oversight. What WOULD fail is a wrong predicate, a dropped entry, a missed
# multiplicity, or a slab-indexing bug -- which is what this is for.
#
# The count is pinned as well as compared. Both arms share the survivor bound,
# the intersect, the classifier and the cofactoriser, so a defect in any of
# them moves both files together and an equality-only test would still pass.
#
# Both slab shapes, because the two kernels index j differently: unslabbed uses
# the local row directly, slabbed adds j_base, and the recording pass is the one
# place that runs once per slab per side.
#
# Counts come out of command substitution and every branch is guarded, because
# `set -e` at the top turns a bare failing run into an abort partway through the
# suite rather than a FAIL line -- see the note above.
for sj in 0 4096; do
    case $sj in
        0) sjarg=""            ; shape="unslabbed" ;;
        *) sjarg="--slab-j $sj"; shape="4 slabs"   ;;
    esac
    nw=$(run --cofactor $sjarg --relations $TMP/rw.txt \
         | grep 'total relations' | tail -1 | awk '{print $NF}') || true
    ns=$(run --cofactor $sjarg --td-record-scalar --relations $TMP/rs.txt \
         | grep 'total relations' | tail -1 | awk '{print $NF}') || true
    if [ "$nw" = "37" ] && [ "$ns" = "37" ] && cmp -s $TMP/rw.txt $TMP/rs.txt; then
        printf 'PASS   %-34s %s, 37 relations, identical\n' "warp vs thread recording" "$shape"
    else
        printf 'FAIL   %-34s %s, expected 37/37 identical, got %s/%s\n' \
               "warp vs thread recording" "$shape" "${nw:-none}" "${ns:-none}"; fail=1
    fi
done

# --sieve-skip is output-identical by construction (RESULTS finding 100), and
# this pins it. Levels 1 and 2 are compared against level 0, which runs none of
# the skip code, so the reference is independent of what is under test.
#
# --slab-j 4095 is the case that matters: it starts slabs on ODD rows (4095,
# 12285), which is the only place the row parity every skip site takes from
# j_base can change an answer. The 4096-row slabs above always start on even
# rows, so dropping j_base from a skip site would still pass there.
for sj in 0 4095; do
    case $sj in
        0) sjarg=""            ; shape="unslabbed"       ;;
        *) sjarg="--slab-j $sj"; shape="odd slab starts" ;;
    esac
    got=""
    ok=1
    for lv in 0 1 2; do
        n=$(run --cofactor $sjarg --sieve-skip $lv --relations $TMP/k$lv.txt \
            | grep 'total relations' | tail -1 | awk '{print $NF}') || true
        got="$got${got:+/}${n:-none}"
        [ "$n" = "37" ] || ok=0
        [ $lv -eq 0 ] || cmp -s $TMP/k0.txt $TMP/k$lv.txt || ok=0
    done
    if [ $ok -eq 1 ]; then
        printf 'PASS   %-34s %s, 37 at 0/1/2, byte-identical\n' "sieve-skip output identity" "$shape"
    else
        printf 'FAIL   %-34s %s, expected 37/37/37 identical, got %s\n' \
               "sieve-skip output identity" "$shape" "$got"; fail=1
    fi
done
# --norm-gate is output-identical by construction (RESULTS finding 141): side
# 0 skips its norm only where side 1 has no survivor, which k_intersect_compact
# drops anyway. The default runs it, so this pins --no-norm-gate, the kernel
# that predates it, to the same 37 byte for byte, and checks each run's banner
# says which it got. Both slab shapes, as for --sieve-skip: the gate's bit
# index is slab-relative.
for sj in 0 4095; do
    case $sj in
        0) sjarg=""            ; shape="unslabbed"       ;;
        *) sjarg="--slab-j $sj"; shape="odd slab starts" ;;
    esac
    run --cofactor $sjarg --relations $TMP/ng1.txt > $TMP/ng1.out || true
    run --cofactor $sjarg --no-norm-gate --relations $TMP/ng0.txt > $TMP/ng0.out || true
    n1=$(grep 'total relations' $TMP/ng1.out | tail -1 | awk '{print $NF}') || true
    n0=$(grep 'total relations' $TMP/ng0.out | tail -1 | awk '{print $NF}') || true
    if [ "$n1" = "37" ] && [ "$n0" = "37" ] && cmp -s $TMP/ng1.txt $TMP/ng0.txt &&
       grep -q -- '--norm-gate: side 0' $TMP/ng1.out &&
       ! grep -q -- '--norm-gate: side 0' $TMP/ng0.out; then
        printf 'PASS   %-34s %s, 37 on and off, byte-identical\n' "norm-gate output identity" "$shape"
    else
        printf 'FAIL   %-34s %s, expected 37/37 identical with the gate on/off, got %s/%s\n' \
               "norm-gate output identity" "$shape" "${n1:-none}" "${n0:-none}"; fail=1
    fi
done
# The refusals keep side 0's apply from reading side 1's bitmap when the fill
# gate is off: under --fill-concurrent the two sides of a q overlap, so it
# would be read while side 1 writes it. The message is checked too, so a run
# refused for some other reason does not pass for this one.
for off in --no-fill-gate --fill-concurrent; do
    if ./bench --pipeline --cadofb $FB --poly $POLY $Q --cofactor --norm-gate $off \
               --relations $TMP/r.txt >$TMP/o 2>&1; then
        printf 'FAIL   %-34s %s accepted, should have been refused\n' "norm-gate without the fill gate" "$off"; fail=1
    elif grep -q 'norm-gate reads side 1' $TMP/o; then
        printf 'PASS   %-34s %s refused\n' "norm-gate without the fill gate" "$off"
    else
        printf 'FAIL   %-34s %s refused, but not for the gate\n' "norm-gate without the fill gate" "$off"; fail=1
    fi
done
# --sparse-apply (row 53, finding 164): row-wide sparse side-0 apply + dense
# overflow fallback, output-identical to dense --norm-gate across unslabbed,
# odd slab row counts, and an odd slab start with an even row count (so 2-row
# runs at an odd global j0). Explicit --sparse-apply on every sparse arm so the
# gate exercises it on non-sm_120 cards too, and asserts the joined slab counts
# in `--sparse-apply used` rather than only the startup banner.
for shape_spec in \
    "unslabbed||37|2-row 1, 1-row 0, dense 0|2-row 0, 1-row 1, dense 0|2-row 1, 1-row 0, dense 0" \
    "odd slab rows|--slab-j 4095|37|2-row 1, 1-row 4, dense 0|2-row 0, 1-row 5, dense 0|2-row 1, 1-row 4, dense 0" \
    "odd start 2-row|--J 4097 --slab-j 2049|any|2-row 0, 1-row 2, dense 0|2-row 0, 1-row 2, dense 0|2-row 1, 1-row 1, dense 0"; do
    IFS='|' read -r shape sjarg want want_a want_1 want_2 <<EOF
$shape_spec
EOF
    run --cofactor $sjarg --no-sparse-apply                     --relations $TMP/sp0.txt > $TMP/sp0.out || true
    run --cofactor $sjarg --sparse-apply                        --relations $TMP/spa.txt > $TMP/spa.out || true
    run --cofactor $sjarg --sparse-apply --sparse-apply-rows 1  --relations $TMP/sp1.txt > $TMP/sp1.out || true
    run --cofactor $sjarg --sparse-apply --sparse-apply-rows 2  --relations $TMP/sp2.txt > $TMP/sp2.out || true
    n0=$(grep 'total relations' $TMP/sp0.out | tail -1 | awk '{print $NF}') || true
    na=$(grep 'total relations' $TMP/spa.out | tail -1 | awk '{print $NF}') || true
    n1=$(grep 'total relations' $TMP/sp1.out | tail -1 | awk '{print $NF}') || true
    n2=$(grep 'total relations' $TMP/sp2.out | tail -1 | awk '{print $NF}') || true
    ok_n=0
    if [ "$want" = "any" ]; then
        [ -n "$n0" ] && [ "$n0" -gt 0 ] 2>/dev/null && [ "$na" = "$n0" ] && [ "$n1" = "$n0" ] && [ "$n2" = "$n0" ] && ok_n=1
    else
        [ "$n0" = "$want" ] && [ "$na" = "$want" ] && [ "$n1" = "$want" ] && [ "$n2" = "$want" ] && ok_n=1
    fi
    if [ "$ok_n" -eq 1 ] &&
       cmp -s $TMP/sp0.txt $TMP/spa.txt && cmp -s $TMP/sp0.txt $TMP/sp1.txt && cmp -s $TMP/sp0.txt $TMP/sp2.txt &&
       ! grep -q -- '--sparse-apply used' $TMP/sp0.out &&
       grep -q -- "--sparse-apply used.*$want_a" $TMP/spa.out &&
       grep -q -- "--sparse-apply used.*$want_1" $TMP/sp1.out &&
       grep -q -- "--sparse-apply used.*$want_2" $TMP/sp2.out; then
        printf 'PASS   %-34s %s, %s dense/auto/1-row/2-row, byte-identical\n' "sparse-apply output identity" "$shape" "$n0"
    else
        printf 'FAIL   %-34s %s, got %s/%s/%s/%s\n' \
               "sparse-apply output identity" "$shape" "${n0:-none}" "${na:-none}" "${n1:-none}" "${n2:-none}"; fail=1
    fi
done
# Overflow fallback (k_apply_ovf_dense): raise side 1's allowance on a 512-row
# slab so 1-row mixes sparse and overflowing blocks (0 < ov1 < 512) and 2-row
# overflows too, while keeping side 0 tight. Compares both emitted candidates
# and complete relations byte-for-byte against dense --no-sparse-apply.
./bench --pipeline --cadofb $FB --poly $POLY $Q --J 512 --allowance 128 --allowance0 68.1 \
    --no-sparse-apply                    --candidates $TMP/ov0.cand --relations $TMP/ov0.txt > $TMP/ov0.out 2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY $Q --J 512 --allowance 128 --allowance0 68.1 \
    --sparse-apply --sparse-apply-rows 1 --candidates $TMP/ov1.cand --relations $TMP/ov1.txt > $TMP/ov1.out 2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY $Q --J 512 --allowance 128 --allowance0 68.1 \
    --sparse-apply --sparse-apply-rows 2 --candidates $TMP/ov2.cand --relations $TMP/ov2.txt > $TMP/ov2.out 2>&1 || true
ov1=$(grep -- '--sparse-apply used' $TMP/ov1.out | sed -n 's/.*dense fallback: \([0-9]*\) block.*/\1/p') || true
ov2=$(grep -- '--sparse-apply used' $TMP/ov2.out | sed -n 's/.*dense fallback: \([0-9]*\) block.*/\1/p') || true
if [ -s $TMP/ov0.cand ] && [ -s $TMP/ov0.txt ] &&
   cmp -s $TMP/ov0.cand $TMP/ov1.cand && cmp -s $TMP/ov0.cand $TMP/ov2.cand &&
   cmp -s $TMP/ov0.txt  $TMP/ov1.txt  && cmp -s $TMP/ov0.txt  $TMP/ov2.txt &&
   [ -n "$ov1" ] && [ "$ov1" -gt 0 ] 2>/dev/null && [ "$ov1" -lt 512 ] 2>/dev/null &&
   [ -n "$ov2" ] && [ "$ov2" -gt 0 ] 2>/dev/null; then
    printf 'PASS   %-34s 1-row %s/512 mixed, 2-row %s ovf, cand+rel identical\n' "sparse-apply overflow fallback" "$ov1" "$ov2"
else
    printf 'FAIL   %-34s ovf blocks 1-row=%s 2-row=%s\n' "sparse-apply overflow fallback" "${ov1:-none}" "${ov2:-none}"; fail=1
fi
# logI 17 chunked apply (finding 196). NO other arm in this script runs above
# logI 16, so without this one the chunk arithmetic -- the halved rpr in both
# Phase 3 and k_apply_ovf_dense, and the (row << LOG_NHALF) | chunk queue id --
# ships entirely untested while the suite reports green. Both arms assert the
# run REACHED the chunked path ("1 chunk/block"), because a shape this script
# silently refused would otherwise pass as "identical to dense".
I17="--logI 17 --region 14"
./bench --pipeline $NOCAL --cadofb $FB --poly $POLY $Q $I17 --J 512 \
    --no-sparse-apply                    --candidates $TMP/h0.cand --relations $TMP/h0.txt > $TMP/h0.out 2>&1 || true
./bench --pipeline $NOCAL --cadofb $FB --poly $POLY $Q $I17 --J 512 \
    --sparse-apply --sparse-apply-rows 1 --candidates $TMP/h1.cand --relations $TMP/h1.txt > $TMP/h1.out 2>&1 || true
hn=$(grep 'total relations' $TMP/h0.out | tail -1 | awk '{print $NF}') || true
if [ -s $TMP/h0.cand ] && [ -s $TMP/h0.txt ] && [ -n "$hn" ] && [ "$hn" -gt 0 ] 2>/dev/null &&
   grep -q '1 chunk/block' $TMP/h1.out &&
   cmp -s $TMP/h0.cand $TMP/h1.cand && cmp -s $TMP/h0.txt $TMP/h1.txt; then
    printf 'PASS   %-34s logI 17, %s relations, cand+rel identical\n' "logI-17 chunked identity" "$hn"
else
    printf 'FAIL   %-34s logI 17 rel=%s chunked=%s, cand %s, rel %s\n' "logI-17 chunked identity" "${hn:-none}" \
        "$(grep -c '1 chunk/block' $TMP/h1.out 2>/dev/null || echo 0)" \
        "$(cmp -s $TMP/h0.cand $TMP/h1.cand && echo same || echo DIFFER)" \
        "$(cmp -s $TMP/h0.txt  $TMP/h1.txt  && echo same || echo DIFFER)"; fail=1
fi
# Same, with side 1's allowance raised so some CHUNKS overflow to
# k_apply_ovf_dense and some do not: the chunk-id round trip only matters when
# the queue is non-empty and partial. The grid is rows << 1 = 1024 at J 512.
./bench --pipeline $NOCAL --cadofb $FB --poly $POLY $Q $I17 --J 512 --allowance 128 --allowance0 68.1 \
    --no-sparse-apply                    --candidates $TMP/hv0.cand --relations $TMP/hv0.txt > $TMP/hv0.out 2>&1 || true
./bench --pipeline $NOCAL --cadofb $FB --poly $POLY $Q $I17 --J 512 --allowance 128 --allowance0 68.1 \
    --sparse-apply --sparse-apply-rows 1 --candidates $TMP/hv1.cand --relations $TMP/hv1.txt > $TMP/hv1.out 2>&1 || true
hv=$(grep -- '--sparse-apply used' $TMP/hv1.out | sed -n 's/.*dense fallback: \([0-9]*\) block.*/\1/p') || true
if [ -s $TMP/hv0.cand ] && [ -s $TMP/hv0.txt ] &&
   grep -q '1 chunk/block' $TMP/hv1.out &&
   [ -n "$hv" ] && [ "$hv" -gt 0 ] 2>/dev/null && [ "$hv" -lt 1024 ] 2>/dev/null &&
   cmp -s $TMP/hv0.cand $TMP/hv1.cand && cmp -s $TMP/hv0.txt $TMP/hv1.txt; then
    printf 'PASS   %-34s logI 17, %s/1024 chunks fell back, cand+rel identical\n' "logI-17 chunked overflow" "$hv"
else
    printf 'FAIL   %-34s logI 17 ovf chunks=%s (want 0<n<1024), chunked=%s, cand %s, rel %s\n' \
        "logI-17 chunked overflow" "${hv:-none}" \
        "$(grep -c '1 chunk/block' $TMP/hv1.out 2>/dev/null || echo 0)" \
        "$(cmp -s $TMP/hv0.cand $TMP/hv1.cand && echo same || echo DIFFER)" \
        "$(cmp -s $TMP/hv0.txt  $TMP/hv1.txt  && echo same || echo DIFFER)"; fail=1
fi

# --sym's walk-cursor SNAPSHOT, at the one shape that exercises it.
#
# The snapshot is only taken when the band is SLABBED, and its element width
# is the COMPACT-dependent walk_t: 8 bytes plain, 4 under COMPACT. Every
# other --sym test in this tree runs at logI 17, which is NOT compact, so a
# hardcoded sizeof(uint64_t) in the copy is right there and the suite reports
# green -- while logI 16 / J 32768, which picks COMPACT *and* splits into
# slabs, dies with "cudaMemcpyAsync ... invalid argument" because the copy is
# twice the allocation. That is the only combination that catches it.
#
# --sym-no-reuse is the control: it groups the orbits and maps every
# follower's basis exactly as --sym does and simply never reads a leader's
# sieve back, so the two must agree BYTE FOR BYTE. The arm asserts it reached
# COMPACT, split into more than one slab, and actually SHARED a q -- with no
# follower there is no snapshot, and the comparison would pass having tested
# nothing.
SYMJOB=../oracle/2_2742L.job
if [ ! -f "$SYMJOB" ]; then
    printf 'FAIL   %-34s %s missing: the only symmetric job in oracle/\n' "--sym slabbed COMPACT snapshot" "$SYMJOB"; fail=1
else
    SY="--poly $SYMJOB --sq-side 1 --logI 16 --region 14 --J 32768 --qrange 100000000: --nq 2"
    ./bench --pipeline --cofactor $NOCAL $SY --sym                --relations $TMP/sy0.txt > $TMP/sy0.out 2>&1 || true
    ./bench --pipeline --cofactor $NOCAL $SY --sym --sym-no-reuse --relations $TMP/sy1.txt > $TMP/sy1.out 2>&1 || true
    syn=$(grep 'total relations' $TMP/sy0.out | tail -1 | awk '{print $NF}') || true
    sysl=$(grep -oE '[0-9]+ slabs' $TMP/sy0.out | tail -1 | grep -oE '^[0-9]+') || true
    sysh=$(grep -oE '[0-9]+ shared' $TMP/sy0.out | tail -1 | grep -oE '^[0-9]+') || true
    if [ -s $TMP/sy0.txt ] && [ -n "$syn" ] && [ "$syn" -gt 0 ] 2>/dev/null &&
       grep -qi 'compact' $TMP/sy0.out && [ "${sysl:-0}" -gt 1 ] 2>/dev/null &&
       [ "${sysh:-0}" -gt 0 ] 2>/dev/null &&
       cmp -s $TMP/sy0.txt $TMP/sy1.txt &&
       ./bench --check-relations $TMP/sy0.txt --poly $SYMJOB 2>&1 | grep -q 'PASS'; then
        printf 'PASS   %-34s COMPACT, %s slabs, %s shared, %s relations, --sym == --sym-no-reuse, norms rebuild\n' \
            "--sym slabbed COMPACT snapshot" "$sysl" "$sysh" "$syn"
    else
        # No `|| echo 0`: grep -c prints 0 AND exits 1 on no match, so the
        # fallback appends a second line and breaks the one-line FAIL format.
        printf 'FAIL   %-34s rel=%s compact=%s slabs=%s shared=%s, relations %s, norms=%s\n' \
            "--sym slabbed COMPACT snapshot" "${syn:-none}" \
            "$(grep -ci 'compact' $TMP/sy0.out 2>/dev/null)" \
            "${sysl:-none}" "${sysh:-none}" \
            "$(cmp -s $TMP/sy0.txt $TMP/sy1.txt && echo same || echo DIFFER)" \
            "$(./bench --check-relations $TMP/sy0.txt --poly $SYMJOB 2>&1 | grep -q 'PASS' && echo ok || echo BAD)"; fail=1
    fi

    # THE PACKED SNAPSHOT (k_sym_walk_pack) AT THE WIDE WALK.
    #
    # WHY THIS ARM HAD TO BE ADDED: every --sym arm above runs at I * J = 2^31,
    # which is <= PL_COMPACT_END, so walk_t is ALREADY uint32_t there and the
    # snapshot copy is a straight memcpy. k_sym_walk_pack -- which narrows
    # 8-byte cursors to 4 and is the whole reason sym_walk halved -- runs only
    # at I * J > 2^31 and was therefore covered by NO gate. The cheap way in is
    # PIPE_TEST_WIDE_WALK=1, which forces the wide specialisation at this same
    # small geometry (pipe_impl_compact_walk and the banner both honour it), so
    # the pack runs without paying for a logI-17 factor base.
    #
    # Three-way: wide --sym must equal wide --sym-no-reuse (the snapshot is
    # read correctly) AND equal the COMPACT sy0.txt from the arm above (the
    # walk specialisation is an optimisation, not a semantic change). A pack
    # that truncated, or a reader that took the wrong width, starts the
    # follower's resieve at the wrong position and loses or invents relations,
    # so byte-identity is the real assertion and "wide" is what proves the path
    # was actually taken. `env`, not a prefix assignment, per the old-bash note
    # in gate-scripts-must-fail.
    # THREE runs, because the pack has TWO callers and they are reached by
    # different paths: the inline side-1 issue, and slab_fill_ahead's
    # apply-only issue on st_sfa (ordered against the previous follower's
    # reader only by the etd wait). The second is the one finding 201 exists
    # to unlock at 16 slabs, and leaving --slab-fill-ahead to the card default
    # here asserted nothing about it -- while the row-88 arm below, which DOES
    # force sfa with --sym, runs at the COMPACT geometry where the snapshot is
    # a plain memcpy and the pack never runs. So wide-walk AND the ahead fill
    # together had no coverage anywhere in this suite.
    env PIPE_TEST_WIDE_WALK=1 ./bench --pipeline --cofactor $NOCAL $SY --sym \
        --relations $TMP/syw0.txt > $TMP/syw0.out 2>&1 || true
    env PIPE_TEST_WIDE_WALK=1 ./bench --pipeline --cofactor $NOCAL $SY --sym \
        --sym-no-reuse --relations $TMP/syw1.txt > $TMP/syw1.out 2>&1 || true
    env PIPE_TEST_WIDE_WALK=1 ./bench --pipeline --cofactor $NOCAL $SY --sym \
        --slab-fill-ahead --relations $TMP/syw2.txt > $TMP/syw2.out 2>&1 || true
    sywn=$(grep 'total relations' $TMP/syw0.out | tail -1 | awk '{print $NF}') || true
    sywsl=$(grep -oE '[0-9]+ slabs' $TMP/syw0.out | tail -1 | grep -oE '^[0-9]+') || true
    sywsh=$(grep -oE '[0-9]+ shared' $TMP/syw0.out | tail -1 | grep -oE '^[0-9]+') || true
    # The ahead fills the sfa run owes, derived exactly as the row-88 arm does:
    # within-q only under --sym, so leaders * (nslab - 2).
    syw2fa=$(grep -oE 'side-1 fill ahead \(--slab-fill-ahead\) +[0-9]+' $TMP/syw2.out \
             | tail -1 | grep -oE '[0-9]+$') || true
    syw2ld=$(grep -oE '[0-9]+ leader\(s\)' $TMP/syw2.out | tail -1 | grep -oE '^[0-9]+') || true
    syw2sl=$(grep -oE '[0-9]+ slabs' $TMP/syw2.out | tail -1 | grep -oE '^[0-9]+') || true
    syw2want=-1
    if [ -n "$syw2ld" ] && [ -n "$syw2sl" ] && [ "$syw2sl" -gt 1 ] 2>/dev/null; then
        syw2want=$((syw2ld * (syw2sl - 2)))
    fi
    # EVERY run is checked for the specialisation, not just syw0. A control
    # that silently ran compact would match byte for byte and the arm would
    # report "wide == wide" having compared wide against compact.
    sywwide=yes
    for f in syw0 syw1 syw2; do
        grep -q 'walk state: wide' $TMP/$f.out || sywwide=no
        ! grep -q 'walk state: compact' $TMP/$f.out || sywwide=no
        ! grep -q 'internal error' $TMP/$f.out || sywwide=no
    done
    if [ -s $TMP/syw0.txt ] && [ -n "$sywn" ] && [ "$sywn" -gt 0 ] 2>/dev/null &&
       [ "$sywwide" = yes ] &&
       [ "${sywsl:-0}" -gt 1 ] 2>/dev/null && [ "${sywsh:-0}" -gt 0 ] 2>/dev/null &&
       [ "$syw2want" -ge 0 ] 2>/dev/null && [ "${syw2fa:-none}" = "$syw2want" ] &&
       grep -q 'within-q only under --sym' $TMP/syw2.out &&
       cmp -s $TMP/syw0.txt $TMP/syw1.txt && cmp -s $TMP/syw0.txt $TMP/sy0.txt &&
       cmp -s $TMP/syw0.txt $TMP/syw2.txt &&
       ./bench --check-relations $TMP/syw0.txt --poly $SYMJOB 2>&1 | grep -q 'PASS'; then
        printf 'PASS   %-34s wide walk, %s slabs, %s shared, %s relations, %s ahead fills, == no-reuse AND == compact AND == sfa, norms rebuild\n' \
            "--sym packed snapshot (wide walk)" "$sywsl" "$sywsh" "$sywn" "$syw2fa"
    else
        # No `|| echo 0` on grep -c: it PRINTS 0 and EXITS 1 on no match, so the
        # fallback appends a second line and the FAIL breaks the one-line format.
        printf 'FAIL   %-34s rel=%s wide3=%s slabs=%s shared=%s ahead=%s/want=%s vs-no-reuse=%s vs-compact=%s vs-sfa=%s norms=%s\n' \
            "--sym packed snapshot (wide walk)" "${sywn:-none}" "$sywwide" \
            "${sywsl:-none}" "${sywsh:-none}" "${syw2fa:-none}" "$syw2want" \
            "$(cmp -s $TMP/syw0.txt $TMP/syw1.txt && echo same || echo DIFFER)" \
            "$(cmp -s $TMP/syw0.txt $TMP/sy0.txt && echo same || echo DIFFER)" \
            "$(cmp -s $TMP/syw0.txt $TMP/syw2.txt && echo same || echo DIFFER)" \
            "$(./bench --check-relations $TMP/syw0.txt --poly $SYMJOB 2>&1 | grep -q 'PASS' && echo ok || echo BAD)"; fail=1
    fi

    # ROW 88: --sym AND --slab-fill-ahead MUST AGREE TO THE BYTE.
    #
    # They were mutually exclusive until row 88. The reason they can now run
    # together is narrow and the failure mode is SILENT: under
    # --slab-fill-ahead a slab's side-1 issue is apply-only, and an apply-only
    # issue jumps past the walk-cursor copy, so unless the AHEAD fill takes
    # that copy itself every follower replays slabs 1..nslab-1 from whatever
    # the previous leader left in the snapshot slice. That is a wrong resieve
    # with no error, no warning and no bad exit status -- only fewer or
    # different relations. Nothing else in this suite compares the two.
    #
    # Byte-identical is the right bar: --slab-fill-ahead moves WHEN the fill
    # is issued and onto which stream, never what it computes.
    #
    # Each precondition is asserted, because every one of them can make the
    # comparison vacuous: > 1 slab (at one slab there is no ahead fill and no
    # snapshot to get wrong), shared > 0 (with nothing shared no follower ever
    # reads the snapshot), and the two banners, so an arm cannot pass by
    # running the same configuration twice.
    ./bench --pipeline --cofactor $NOCAL $SY --sym --no-slab-fill-ahead \
        --relations $TMP/sy3.txt > $TMP/sy3.out 2>&1 || true
    ./bench --pipeline --cofactor $NOCAL $SY --sym --slab-fill-ahead \
        --relations $TMP/sy4.txt > $TMP/sy4.out 2>&1 || true
    sy3n=$(grep 'total relations' $TMP/sy3.out | tail -1 | awk '{print $NF}') || true
    sy4n=$(grep 'total relations' $TMP/sy4.out | tail -1 | awk '{print $NF}') || true
    sy4sh=$(grep -oE '[0-9]+ shared' $TMP/sy4.out | tail -1 | grep -oE '^[0-9]+') || true
    sy4sl=$(grep -oE '[0-9]+ slabs' $TMP/sy4.out | tail -1 | grep -oE '^[0-9]+') || true
    # HOW MANY AHEAD FILLS SHOULD HAVE RUN, derived rather than eyeballed.
    # Within-q only (the across-q fill is off under --sym), so each LEADER
    # gets one for slabs 2..nslab-1 and a follower gets none: exactly
    # leaders * (nslab - 2), for the reason spelled out at sy4fx below. This
    # is what catches an ahead fill that silently
    # stopped running -- the identity arm above cannot, since "no ahead fill
    # at all" is trivially identical to "ahead fill off". It also catches the
    # converse, which actually happened: sv_sfa is assigned only in
    # issue_side1, which a follower never calls, so it stayed stale from the
    # leader and every follower slab counted (and re-timed) a fill that was
    # not its own -- 7 of 8 reported where 3 ran, with relations correct.
    sy4fa=$(grep -oE 'side-1 fill ahead \(--slab-fill-ahead\) +[0-9]+' $TMP/sy4.out \
            | tail -1 | grep -oE '[0-9]+$') || true
    sy4ld=$(grep -oE '[0-9]+ leader\(s\)' $TMP/sy4.out | tail -1 | grep -oE '^[0-9]+') || true
    # leaders * (nslab - 2), NOT (nslab - 1): under --sym the ahead fill is not
    # issued from slab 0, because slab 0 is issued at the PREVIOUS q's last slab
    # and would write a snapshot slice a still-running follower is reading (at
    # nslab == 2, its last slab's, before that TD is even enqueued). So slabs 1
    # AND 0 fill inline and slabs 2..nslab-1 run ahead.
    #
    # Asserted as a CEILING plus "nothing was skipped", not as equality: a soft
    # skip (bucket overflow) breaks out before n_slab_fill_ahead is incremented,
    # so a legitimately skipped slab lowers the count and an equality test would
    # send a reader after a scheduling bug that is really an overflow.
    sy4fx=$(( ${sy4ld:-0} * (${sy4sl:-1} - 2) ))
    sy4sk=$(grep -cE 'soft skip|bucket overflow' $TMP/sy4.out 2>/dev/null || echo 0)
    if [ -s $TMP/sy3.txt ] && [ -n "$sy3n" ] && [ "$sy3n" -gt 0 ] 2>/dev/null &&
       [ -n "$sy4n" ] && [ "$sy4n" -gt 0 ] 2>/dev/null &&
       [ "${sy4sl:-0}" -gt 1 ] 2>/dev/null && [ "${sy4sh:-0}" -gt 0 ] 2>/dev/null &&
       ! grep -q -- '--slab-fill-ahead: each later slab' $TMP/sy3.out &&
       grep -q -- '--slab-fill-ahead: each later slab' $TMP/sy4.out &&
       grep -q 'within-q only under --sym' $TMP/sy4.out &&
       ! grep -q 'internal error' $TMP/sy4.out &&
       [ -n "$sy4fa" ] && [ "$sy4fx" -gt 0 ] 2>/dev/null &&
       [ "$sy4fa" -le "$sy4fx" ] 2>/dev/null &&
       { [ "$sy4fa" -eq "$sy4fx" ] 2>/dev/null || [ "$sy4sk" -gt 0 ] 2>/dev/null; } &&
       cmp -s $TMP/sy3.txt $TMP/sy4.txt; then
        printf 'PASS   %-34s %s slabs, %s shared, %s ahead fills (= %s leader x nslab-2), %s relations, sfa on == sfa off\n' \
            "--sym with --slab-fill-ahead" "$sy4sl" "$sy4sh" "$sy4fa" "$sy4ld" "$sy4n"
    else
        printf 'FAIL   %-34s off=%s on=%s slabs=%s shared=%s %s off-sfa-banner=%s on-banner=%s withinq=%s ierr=%s relations %s\n' \
            "--sym with --slab-fill-ahead" "${sy3n:-none}" "${sy4n:-none}" \
            "${sy4sl:-none}" "${sy4sh:-none}" \
            "ahead=${sy4fa:-none}/want=$sy4fx/skips=$sy4sk" \
            "$(grep -c -- '--slab-fill-ahead: each later slab' $TMP/sy3.out 2>/dev/null || echo 0)" \
            "$(grep -c -- '--slab-fill-ahead: each later slab' $TMP/sy4.out 2>/dev/null || echo 0)" \
            "$(grep -c 'within-q only under --sym' $TMP/sy4.out 2>/dev/null || echo 0)" \
            "$(grep -c 'internal error' $TMP/sy4.out 2>/dev/null || echo 0)" \
            "$(cmp -s $TMP/sy3.txt $TMP/sy4.txt && echo same || echo DIFFER)"; fail=1
    fi

    # THE 2-SLAB PLAN, which is where this pair was actually broken.
    #
    # nslab == 2 is the MINIMUM slabbed plan and the only one where the
    # snapshot slice an ahead fill would write at the q boundary (slice 1) is
    # also the running q's LAST slab -- whose trial division the host has not
    # enqueued yet, so no event can order the two and a follower replays side 1
    # from the next leader's cursors. Wrong relations, no error, exit 0.
    # The 4-slab arm above and the 8-slab A/B both miss it by construction:
    # there slice 1 is never the last slab's. Keep this arm even if the slab-0
    # skip that fixes it is ever revisited -- it is the only coverage.
    SY2="--poly $SYMJOB --sq-side 1 --logI 16 --region 14 --J 16384 --qrange 100000000: --nq 4"
    ./bench --pipeline --cofactor $NOCAL $SY2 --sym --no-slab-fill-ahead \
        --relations $TMP/sy5.txt > $TMP/sy5.out 2>&1 || true
    ./bench --pipeline --cofactor $NOCAL $SY2 --sym --slab-fill-ahead \
        --relations $TMP/sy6.txt > $TMP/sy6.out 2>&1 || true
    sy5n=$(grep 'total relations' $TMP/sy5.out | tail -1 | awk '{print $NF}') || true
    sy6n=$(grep 'total relations' $TMP/sy6.out | tail -1 | awk '{print $NF}') || true
    sy6sl=$(grep -oE '[0-9]+ slabs' $TMP/sy6.out | tail -1 | grep -oE '^[0-9]+') || true
    sy6sh=$(grep -oE '[0-9]+ shared' $TMP/sy6.out | tail -1 | grep -oE '^[0-9]+') || true
    # At 2 slabs there is no within-q slab to run ahead of, so the honest
    # expectation is ZERO ahead fills -- asserted, because "0 because the
    # feature quietly did nothing everywhere" and "0 because 2 slabs have
    # nowhere to put one" must not be confusable: the slab count is asserted
    # with it, and the 4-slab arm above proves non-zero on the same binary.
    sy6fa=$(grep -oE 'side-1 fill ahead \(--slab-fill-ahead\) +[0-9]+' $TMP/sy6.out \
            | tail -1 | grep -oE '[0-9]+$') || echo
    if [ -s $TMP/sy5.txt ] && [ -n "$sy5n" ] && [ "$sy5n" -gt 0 ] 2>/dev/null &&
       [ -n "$sy6n" ] && [ "$sy6n" -gt 0 ] 2>/dev/null &&
       [ "${sy6sl:-0}" -eq 2 ] 2>/dev/null && [ "${sy6sh:-0}" -gt 0 ] 2>/dev/null &&
       [ "${sy6fa:-0}" -eq 0 ] 2>/dev/null &&
       ! grep -q 'internal error' $TMP/sy6.out &&
       cmp -s $TMP/sy5.txt $TMP/sy6.txt; then
        printf 'PASS   %-34s 2 slabs, %s shared, 0 ahead fills, %s relations, sfa on == sfa off\n' \
            "--sym + sfa at the 2-slab plan" "$sy6sh" "$sy6n"
    else
        printf 'FAIL   %-34s off=%s on=%s slabs=%s shared=%s ahead=%s ierr=%s relations %s\n' \
            "--sym + sfa at the 2-slab plan" "${sy5n:-none}" "${sy6n:-none}" \
            "${sy6sl:-none}" "${sy6sh:-none}" "${sy6fa:-none}" \
            "$(grep -c 'internal error' $TMP/sy6.out 2>/dev/null || echo 0)" \
            "$(cmp -s $TMP/sy5.txt $TMP/sy6.txt && echo same || echo DIFFER)"; fail=1
    fi

    # A SAVED TUNING MUST REACH --sym's RUN, AND ITS RESULT MUST NOT MOVE.
    #
    # tuned_step runs AFTER bench_main's --sym handling and overwrites a saved
    # value outright rather than only filling in a negative. While the two
    # features were exclusive that resurrected a suppressed flag and killed
    # every symmetric job on any card whose tuned.txt carried it -- a field
    # failure, since tuned.txt ships with the clients. Row 88 makes the flag
    # legal, so the assertion flips: it must be APPLIED, must be ACTIVE, and
    # must still give sy3's relations to the byte.
    #
    # The entry is built from bench's OWN `tuned-run:` line, which prints the
    # exact lookup key, so this works on any card instead of hardcoding one.
    # "Applied" is asserted because a key that failed to match would make the
    # run pass having tested nothing at all.
    tr=$(grep -m1 '^tuned-run: ' $TMP/sy0.out | sed 's/^tuned-run: //')
    if [ -z "$tr" ]; then
        printf 'FAIL   %-34s no tuned-run line to build a key from\n' "--sym vs a saved --slab-fill-ahead"; fail=1
    else
        TC=$TMP/symtuned; mkdir -p $TC/cuda-sieve
        { echo "# cuda-sieve tuned v1"
          echo "# card|cc|SMs|logI|J|region|nslab|side|alim|rlim|policy|flags|note"
          printf '%s|%s|%s|%s|%s|%s|--slab-fill-ahead|cofcheck --sym regression probe\n' \
            "$(echo "$tr" | cut -d'|' -f1-6)" "${sysl:-1}" \
            "$(echo "$tr" | cut -d'|' -f7)" "$(echo "$tr" | cut -d'|' -f8)" \
            "$(echo "$tr" | cut -d'|' -f9)" "$(echo "$tr" | cut -d'|' -f10)"
        } > $TC/cuda-sieve/tuned.txt
        # `|| sy2rc=$?`, NOT `|| true` then `$?`: set -e (line 11) otherwise
        # kills the suite at this line, so sy2rc is never read, the FAIL row
        # never prints and the arms below never run -- the report looks
        # truncated instead of failed. `|| true` would fix the abort and
        # break the test, since $? would then always be true's 0 and the rc
        # assertion would pass for every possible failure.
        sy2rc=0
        XDG_CONFIG_HOME=$TC ./bench --pipeline --cofactor $NOCAL $SY \
            --relations $TMP/sy2.txt > $TMP/sy2.out 2>&1 || sy2rc=$?
        sy2n=$(grep 'total relations' $TMP/sy2.out | tail -1 | awk '{print $NF}') || true
        if [ "$sy2rc" -eq 0 ] && [ -n "$sy2n" ] && [ "$sy2n" -gt 0 ] 2>/dev/null &&
           grep -q 'applied --slab-fill-ahead' $TMP/sy2.out &&
           grep -q -- '--slab-fill-ahead: each later slab' $TMP/sy2.out &&
           ! grep -q 'internal error' $TMP/sy2.out &&
           cmp -s $TMP/sy2.txt $TMP/sy3.txt; then
            printf 'PASS   %-34s saved sfa applied+active, %s relations, == sfa off\n' "--sym vs a saved --slab-fill-ahead" "$sy2n"
        else
            printf 'FAIL   %-34s rc=%s rel=%s sfa-applied=%s sfa-active=%s ierr=%s relations %s\n' \
                "--sym vs a saved --slab-fill-ahead" "$sy2rc" "${sy2n:-none}" \
                "$(grep -c 'applied --slab-fill-ahead' $TMP/sy2.out 2>/dev/null || echo 0)" \
                "$(grep -c -- '--slab-fill-ahead: each later slab' $TMP/sy2.out 2>/dev/null || echo 0)" \
                "$(grep -c 'internal error' $TMP/sy2.out 2>/dev/null || echo 0)" \
                "$(cmp -s $TMP/sy2.txt $TMP/sy3.txt && echo same || echo DIFFER)"; fail=1
        fi
    fi
fi
# Row 75: adaptive per-slab overflow selector in auto mode. At allowance 145
# (~60% 1-row overflow <= 99%) auto stays in 1-row for all 3 q; at allowance
# 160 (100% overflow > 99% on q=0) auto switches to dense on q=1..2, both
# byte-identical to --no-sparse-apply.
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 --allowance 145 --allowance0 68.1 \
    --no-sparse-apply --relations $TMP/ad0_lo.txt > $TMP/ad0_lo.out 2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 --allowance 145 --allowance0 68.1 \
    --sparse-apply    --relations $TMP/ada_lo.txt > $TMP/ada_lo.out 2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 --allowance 160 --allowance0 68.1 \
    --no-sparse-apply --relations $TMP/ad0_hi.txt > $TMP/ad0_hi.out 2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 --allowance 160 --allowance0 68.1 \
    --sparse-apply    --relations $TMP/ada_hi.txt > $TMP/ada_hi.out 2>&1 || true
if [ -s $TMP/ad0_lo.txt ] && [ -s $TMP/ad0_hi.txt ] &&
   cmp -s $TMP/ad0_lo.txt $TMP/ada_lo.txt && cmp -s $TMP/ad0_hi.txt $TMP/ada_hi.txt &&
   grep -q -- '--sparse-apply used.*2-row 0, 1-row 3, dense 0' $TMP/ada_lo.out &&
   grep -q -- '--sparse-apply used.*2-row 0, 1-row 1, dense 2' $TMP/ada_hi.out; then
    printf 'PASS   %-34s mid-ovf->1-row (3/0), hi-ovf->dense (1/2), identical\n' "sparse-apply adaptive overflow"
else
    printf 'FAIL   %-34s lo=%s hi=%s\n' "sparse-apply adaptive overflow" \
           "$(grep -- '--sparse-apply used' $TMP/ada_lo.out || true)" \
           "$(grep -- '--sparse-apply used' $TMP/ada_hi.out || true)"; fail=1
fi
# Row 76: 1-slab --fill-ahead early rank on st_rs + Q32 reporting. On 3 q,
# --fill-ahead must run early rank on q=0..1 (2 q) and match --no-fill-ahead
# byte-for-byte.
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 $PIN --cofactor \
    --fill-ahead    --relations $TMP/rk_on.txt  > $TMP/rk_on.out  2>&1 || true
./bench --pipeline --cadofb $FB --poly $POLY --qrange 120000053: --nq 3 --J 512 $PIN --cofactor \
    --no-fill-ahead --relations $TMP/rk_off.txt > $TMP/rk_off.out 2>&1 || true
if [ -s $TMP/rk_on.txt ] && cmp -s $TMP/rk_on.txt $TMP/rk_off.txt &&
   grep -q 'rank scan ahead (--fill-ahead).*2 q' $TMP/rk_on.out &&
   ! grep -q 'rank scan ahead (--fill-ahead)' $TMP/rk_off.out &&
   grep -q 'Q32 thread tier used.*of .* prepared q on side 1' $TMP/rk_on.out; then
    printf 'PASS   %-34s 2/3 q on st_rs, Q32 reported, identical\n' "fill-ahead early rank"
else
    printf 'FAIL   %-34s on=%s off=%s\n' "fill-ahead early rank" \
           "$(grep -E 'rank scan ahead|Q32 thread tier' $TMP/rk_on.out | tr '\n' ';' || true)" \
           "$(grep -E 'rank scan ahead|Q32 thread tier' $TMP/rk_off.out | tr '\n' ';' || true)"; fail=1
fi
for off in --no-norm-gate --no-fill-gate --fill-concurrent; do
    if ./bench --pipeline --cadofb $FB --poly $POLY $Q --cofactor --sparse-apply $off \
               --relations $TMP/r.txt >$TMP/o 2>&1; then
        printf 'FAIL   %-34s %s accepted, should have been refused\n' "sparse-apply without norm-gate" "$off"; fail=1
    elif grep -q 'sparse-apply needs --norm-gate' $TMP/o; then
        printf 'PASS   %-34s %s refused\n' "sparse-apply without norm-gate" "$off"
    else
        printf 'FAIL   %-34s %s refused, but not for norm-gate\n' "sparse-apply without norm-gate" "$off"; fail=1
    fi
done
if ./bench --pipeline --cadofb $FB --poly $POLY $Q --cofactor --sparse-apply-rows 1 --no-sparse-apply \
           --relations $TMP/r.txt >$TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "sparse-apply-rows without sparse"; fail=1
elif grep -q 'sparse-apply-rows needs --sparse-apply' $TMP/o; then
    printf 'PASS   %-34s refused\n' "sparse-apply-rows without sparse"
else
    printf 'FAIL   %-34s refused, but for the wrong reason\n' "sparse-apply-rows without sparse"; fail=1
fi
for badshape in "--apply-threads 256" "--logI 11 --region 11" "--region 5"; do
    if ./bench --pipeline --cadofb $FB --poly $POLY $Q --cofactor --sparse-apply $badshape \
               --relations $TMP/r.txt >$TMP/o 2>&1; then
        printf 'FAIL   %-34s %s accepted, should have been refused\n' "sparse-apply unsupported shape" "$badshape"; fail=1
    elif grep -q 'sparse-apply needs logI in' $TMP/o; then
        printf 'PASS   %-34s %s refused\n' "sparse-apply unsupported shape" "$badshape"
    else
        printf 'FAIL   %-34s %s refused, but for the wrong reason\n' "sparse-apply unsupported shape" "$badshape"; fail=1
    fi
done
expect_refused "sieve-skip not an integer"      --sieve-skip two
expect_refused "bkthresh below I"               --bkthresh 16384
expect_refused "bkthresh above 2^30"            --bkthresh 2147483648

# Post-cofactor reconstruction: what was EMITTED must rebuild both norms. The
# pre-split gate cannot see this, and a corrupted factor is the negative control.
for f in inline s1; do
    if ./bench --check-relations $TMP/$f.txt --poly $POLY 2>&1 | grep -q PASS; then
        printf 'PASS   %-34s %s\n' "emitted factors rebuild norms" "$f"
    else
        printf 'FAIL   %-34s %s\n' "emitted factors rebuild norms" "$f"; fail=1
    fi
done
sed '1s/:\([0-9a-f]*\),/:\1f,/' $TMP/inline.txt > $TMP/corrupt.txt
if ./bench --check-relations $TMP/corrupt.txt --poly $POLY 2>&1 | grep -q FAIL; then
    printf 'PASS   %-34s corruption detected\n' "reconstruction negative control"
else
    printf 'FAIL   %-34s corruption NOT detected\n' "reconstruction negative control"; fail=1
fi

# The corruption control above only proves the gate notices a factor that does
# not DIVIDE. It says nothing about the failure that is actually likely here: a
# cofactor split that stops early and emits p*q as one "prime". That divides
# perfectly, rebuilds the norm to 1, and passed every check this gate had until
# the primality test was added -- so it needs its own control, built by merging
# a relation's first two side-0 factors into their product.
made=0
while IFS= read -r ln; do
    if [ $made = 0 ]; then
        case ${ln%%:*} in \#*) printf '%s\n' "$ln"; continue;; esac
        ab=${ln%%:*}; rest=${ln#*:}; s0=${rest%%:*}; s1=${rest#*:}
        case $s0 in
        *,*) f1=${s0%%,*}; tl=${s0#*,}; f2=${tl%%,*}; tl2=${tl#*,}
             p=$(( 0x$f1 * 0x$f2 ))
             # Must stay under 2^32 or the range check rejects it first and the
             # control passes without ever exercising primality.
             if [ $p -le 4294967295 ]; then
                 if [ "$tl" = "$f2" ]; then s0=$(printf '%x' $p)
                 else s0="$(printf '%x' $p),$tl2"; fi
                 ln="$ab:$s0:$s1"; made=1
             fi ;;
        esac
    fi
    printf '%s\n' "$ln"
done < $TMP/inline.txt > $TMP/composite.txt
if [ $made = 0 ]; then
    printf 'SKIP   %-34s no relation with two small side-0 factors\n' \
        "primality negative control"
elif ./bench --check-relations $TMP/composite.txt --poly $POLY 2>&1 | grep -q FAIL; then
    printf 'PASS   %-34s composite factor detected\n' "primality negative control"
else
    printf 'FAIL   %-34s composite NOT detected\n' "primality negative control"; fail=1
fi

# ---- generated-band control ---------------------------------------------
# Three ideals exercise all generator handoffs: q0 is cached for norm setup,
# q1 is the first pull inside run_pipeline, and q2 is another root from the
# stream. Compare with the exact oracle pairs, then make the count cap compete
# with an unreachable relation target so its termination message is gated too.
cat >$TMP/q3 <<EOF
120000007 30589397
120000053 112625526
120000103 21725368
EOF
gout=$(./bench --pipeline --cadofb $FB --poly $POLY \
       --qrange 120000000:120000200 --nq 3 --target-rels 999999 $PIN \
       --relations $TMP/qgen.txt 2>&1 || true)
lout=$(./bench --pipeline --cadofb $FB --poly $POLY --qlist $TMP/q3 --nq 10 $PIN \
       --relations $TMP/qlist.txt 2>&1 || true)
if printf '%s' "$gout" | grep -q '\[--nq 3 reached\]' &&
   printf '%s' "$gout" | grep -q 'note: --nq 3 reached.*--target-rels 999999 was not reached' &&
   printf '%s' "$gout" | grep -q -- '--- band of 3 special-q ---' &&
   printf '%s' "$lout" | grep -q -- '--- band of 3 special-q ---' &&
   printf '%s' "$lout" | grep -q '100.0%' &&
   cmp -s $TMP/qgen.txt $TMP/qlist.txt; then
    printf 'PASS   %-34s cached + streamed q, byte-identical\n' \
        "multi-q generated band"
else
    printf 'FAIL   %-34s generator/list mismatch or bad terminal status\n' \
        "multi-q generated band"; fail=1
fi

# qmin == 0 is a valid spelling that normalises to the first prime. It used to
# double as the parser's "--qrange absent" sentinel, silently dropping 0:MAX
# and running the unrelated single-q default instead.
zero=$(./bench --pipeline --cadofb $FB --poly $POLY --qrange 0:1 $PIN 2>&1 || true)
if printf '%s' "$zero" | grep -q 'no affine special-q roots in \[0, 1\]'; then
    printf 'PASS   %-34s parsed as an empty generated band\n' "zero qrange lower bound"
else
    printf 'FAIL   %-34s qrange was dropped or misreported\n' "zero qrange lower bound"; fail=1
fi

# A partial warp has no lane 31 for k_intersect_compact to broadcast its atomic
# base from. This used to be caught only by the survivor/rank cross-check, i.e.
# after a full band had run.
if ./bench --threads 33 --poly $POLY 2>&1 | grep -q 'multiple of 32'; then
    printf 'PASS   %-34s --threads 33 rejected\n' "warp-multiple guard"
else
    printf 'FAIL   %-34s --threads 33 accepted\n' "warp-multiple guard"; fail=1
fi

# Row j = 0 (finding 156), on ../oracle/c135.job with the factor base built
# in-process. At q = 1866083 the q-lattice's point (-1, 0) is (a, b) =
# (43551, 2), and the bucketed primes 13001 and 19289 hit only row 0, so they
# got no walk and trial division never saw them. Binaries before the fix
# emitted that relation twice (from i = +-1), listing 13001*19289 as one large
# prime; CADO's dup2 aborts on it. Row 0 is now dropped, so: the relations
# must pass --check-relations (every factor prime, both norms rebuilt),
# (43551,2) must be absent, no line may repeat, and the count is pinned
# (ROW0_WANT; the binary before the fix wrote ROW0_WANT + 2, with 2 composite
# lines). Allowances pinned to what the policy derived at this q, for the same
# reason as PIN above, and the cofactoriser pinned to the defaults it derived
# (ECM both sides, 4 rounds of 8 curves, B1/B2 100/3000 on side 0 and
# 140/4200 on side 1), so a change of default does not move ROW0_WANT.
ROW0_WANT=365
C135="--pipeline --cofactor --poly ../oracle/c135.job --logI 13 --J 4096 --region 13 --maxbits 13 --sq-side 1 --lambda0 1.89 --lambda1 1.94 --allowance 58.2 --allowance0 54.81 --cof-ecm --cof-rounds 4 --ecm-curves 8 --ecm-b1-0 100 --ecm-b2-0 3000 --ecm-b1-1 140 --ecm-b2-1 4200 --qrange 1866083:1866084"
if ./bench $C135 --relations $TMP/row0.txt > $TMP/row0.out 2>&1; then
    got=$(grep -vc '^#' $TMP/row0.txt || true)
    nab=$(grep -c '^43551,2:' $TMP/row0.txt || true)
    ndup=$(grep -v '^#' $TMP/row0.txt | sort | uniq -d | wc -l)
    if ./bench --poly ../oracle/c135.job --check-relations $TMP/row0.txt > $TMP/row0.chk 2>&1; then chk=ok; else chk=FAIL; fi
    if [ "$got" = "$ROW0_WANT" ] && [ "$nab" = 0 ] && [ "$ndup" = 0 ] && [ $chk = ok ]; then
        printf 'PASS   %-34s %s relations, none on row 0, all prime\n' "row 0 dropped (c135, finding 156)" "$got"
    else
        printf 'FAIL   %-34s %s relations (want %s), (43551,2) x%s, %s repeated, check-relations %s\n' \
            "row 0 dropped (c135, finding 156)" "$got" "$ROW0_WANT" "$nab" "$ndup" "$chk"
        tail -1 $TMP/row0.chk | sed 's/^/       /'; fail=1
    fi
else
    printf 'FAIL   %-34s bench exited nonzero\n' "row 0 dropped (c135, finding 156)"
    tail -5 $TMP/row0.out | sed 's/^/       /'; fail=1
fi

# A q whose only two-sided survivors are row 0's (+-1, 0) is an empty q, not a
# fault (finding 156). J = 1 sieves row 0 alone. At q = 8087413, first root,
# (+-1, 0) survive both sides: the binary before the fix wrote them as two
# copies of a relation with a composite factor, and the first build that
# dropped row 0 died on "no survivors at this q". Required now: exit 0, the
# two points reported dropped (--verbose-q), no relation. A q with no survivors
# at all is still fatal (skipcheck.sh).
C135J1="--pipeline --cofactor --poly ../oracle/c135.job --logI 13 --J 1 --region 13 --maxbits 13 --sq-side 1 --lambda0 1.89 --lambda1 1.94 --allowance 58.2 --allowance0 54.81 --verbose-q --qrange 8087413: --nq 1"
rm -f $TMP/row0j1.txt $TMP/row0j1.txt.*
if ./bench $C135J1 --relations $TMP/row0j1.txt > $TMP/row0j1.out 2>&1; then
    got=$(grep -vc '^#' $TMP/row0j1.txt || true)
    if [ "$got" = 0 ] && grep -qF 'q=8087413: 2 row-0 points (+-1, 0) dropped' $TMP/row0j1.out; then
        printf 'PASS   %-34s exit 0, 2 dropped, no relation\n' "row-0-only q is empty, not fatal"
    else
        printf 'FAIL   %-34s %s relations, or the 2 dropped points not reported\n' "row-0-only q is empty, not fatal" "$got"
        grep -E '^  q=' $TMP/row0j1.out | sed 's/^/       /'; fail=1
    fi
else
    printf 'FAIL   %-34s bench exited nonzero\n' "row-0-only q is empty, not fatal"
    tail -3 $TMP/row0j1.out | sed 's/^/       /'; fail=1
fi

# J above the bucket threshold is refused for anything that writes relations
# (finding 156): bucketed primes with a projective root would miss trial
# division on rows p, 2p, ... Refused for that reason, not another.
if ./bench --pipeline --cofactor --poly ../oracle/c135.job --logI 13 --J 16384 --region 13 --maxbits 13 --sq-side 1 --qrange 1866083:1866084 \
           --relations $TMP/jg.txt > $TMP/jg.out 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "J above bkthresh, relations"; fail=1
elif grep -q 'above the bucket threshold' $TMP/jg.out; then
    printf 'PASS   %-34s refused\n' "J above bkthresh, relations"
else
    printf 'FAIL   %-34s refused, but not by the J guard\n' "J above bkthresh, relations"
    tail -2 $TMP/jg.out | sed 's/^/       /'; fail=1
fi

# ---- --norm interp (row 57, finding 167) ---------------------------------
# Guarded 128-cell quadratic log-norm interpolation on side 1: default under
# --norm interp (row 57, finding 167): default on timed architectures
# (sm_86, sm_89, sm_90, sm_120) under --pipeline when the launch shape fits (falling
# back to exact Horner on unsupported shapes or untimed cards, while explicit
# --norm interp on unsupported shapes is refused), with --norm horner restoring
# exact Horner. Explicit --norm interp arms exercise the kernel on untimed
# cards too; the bare default arm checks whichever default this card takes.
out=$(run --cofactor --relations $TMP/interp_def.txt || true)
ni_rel=$(grep -vc '^#' $TMP/interp_def.txt 2>/dev/null || true)
if [ -s $TMP/interp_def.txt ] && [ "$ni_rel" = "37" ] &&
   printf '%s\n' "$out" | grep -qE -- "--norm (interp:.*; this card's default\)|horner:.*this card's default)" &&
   ./bench --poly $POLY --check-relations $TMP/interp_def.txt >/dev/null 2>&1; then
    printf 'PASS   %-34s %s relations verified, default banner present\n' "--norm default (unslabbed)" "$ni_rel"
else
    printf 'FAIL   %-34s rels=%s\n' "--norm default (unslabbed)" "${ni_rel:-0}"; fail=1
fi
out=$(run --cofactor --norm interp --slab-j 4096 --relations $TMP/interp_sl.txt || true)
ni_sl=$(grep -vc '^#' $TMP/interp_sl.txt 2>/dev/null || true)
if [ -s $TMP/interp_sl.txt ] && [ "$ni_sl" = "37" ] &&
   printf '%s\n' "$out" | grep -q -- '--norm interp:' &&
   ./bench --poly $POLY --check-relations $TMP/interp_sl.txt >/dev/null 2>&1; then
    printf 'PASS   %-34s %s relations verified\n' "--norm interp (slabbed)" "$ni_sl"
else
    printf 'FAIL   %-34s rels=%s\n' "--norm interp (slabbed)" "${ni_sl:-0}"; fail=1
fi
out=$(run --cofactor --norm horner --relations $TMP/horner.txt || true)
nh_rel=$(grep -vc '^#' $TMP/horner.txt 2>/dev/null || true)
if [ -s $TMP/horner.txt ] && [ "$nh_rel" = "37" ] &&
   printf '%s\n' "$out" | grep -q -- '--norm horner: side 1' &&
   ./bench --poly $POLY --check-relations $TMP/horner.txt >/dev/null 2>&1; then
    printf 'PASS   %-34s %s relations verified, banner present\n' "--norm horner (explicit opt-out)" "$nh_rel"
else
    printf 'FAIL   %-34s rels=%s\n' "--norm horner (explicit opt-out)" "${nh_rel:-0}"; fail=1
fi
out=$(run --cofactor --apply-threads 256 --relations $TMP/interp_fb.txt || true)
nfb_rel=$(grep -vc '^#' $TMP/interp_fb.txt 2>/dev/null || true)
if [ -s $TMP/interp_fb.txt ] && [ "$nfb_rel" = "37" ] &&
   printf '%s\n' "$out" | grep -q -- '--norm horner:.*default interp needs' &&
   ./bench --poly $POLY --check-relations $TMP/interp_fb.txt >/dev/null 2>&1; then
    printf 'PASS   %-34s fell back to exact Horner (%s rels)\n' "--norm default shape fallback" "$nfb_rel"
else
    printf 'FAIL   %-34s rels=%s\n' "--norm default shape fallback" "${nfb_rel:-0}"; fail=1
fi
if ./bench --pipeline --cadofb $FB --poly $POLY $Q --norm const \
           --relations $TMP/r.txt >$TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "--norm const under --pipeline"; fail=1
elif grep -q -- '--norm const applies to the benchmark harness' $TMP/o; then
    printf 'PASS   %-34s refused\n' "--norm const under --pipeline"
else
    printf 'FAIL   %-34s refused, but for the wrong reason\n' "--norm const under --pipeline"; fail=1
fi
if ./bench --pipeline --cadofb $FB --poly $POLY $Q --norm interp --region 10 \
           --relations $TMP/r.txt >$TMP/o 2>&1; then
    printf 'FAIL   %-34s accepted, should have been refused\n' "--norm interp unsupported shape"; fail=1
elif grep -q -- '--norm interp needs' $TMP/o; then
    printf 'PASS   %-34s refused\n' "--norm interp unsupported shape"
else
    printf 'FAIL   %-34s refused, but for the wrong reason\n' "--norm interp unsupported shape"; fail=1
fi

[ $fail = 0 ] && echo "cofactor golden test passed" || { echo "cofactor golden test FAILED"; exit 1; }
