#!/bin/sh
# calibcheck.sh -- the startup slab calibration (slabcal.cuh) on this card.
#
#   make calibcheck              (from bench/, after make)
#   BENCH=./bench NQ=12 sh calibcheck.sh
#
# Which plan calibration picks depends on the card -- that is the point of it
# -- so this gate asserts what must hold on EVERY card, never a slab count:
#
#   1. a calibrated run says what it measured, exactly once, and the band then
#      runs the plan it reported ("slab-calib: N rows/slab" against the
#      j-slabbing line and the tuned-plan line);
#   2. the probe bands are silent on stdout -- one "=== pipeline:" banner and
#      one band summary, the real band's -- because scripts grep this output
#      and a probe's lines describe a plan the band does not run (tune.sh
#      decides --slab-fill-ahead eligibility from one of them);
#   3. --no-slab-calib and --slab-j each turn it off completely;
#   4. --slab-j at the calibrated plan runs the identical plan;
#   5. all four runs emit the SAME relation file, byte for byte: the slab plan
#      moves work, never results.
#
# Measured control for 2: the build before the probes' stdout was muted
# printed every probe's banner (a T4 calibrated run's log was 251 lines
# against 129 with --no-slab-calib), which assertion 2 fails.
set -u
BENCH=${BENCH:-./bench}
NQ=${NQ:-12}
[ -x "$BENCH" ] || { echo "calibcheck: no $BENCH -- run make first"; exit 2; }
"$BENCH" --help 2>/dev/null | grep -q -- '--no-slab-calib' ||
    { echo "calibcheck: $BENCH has no --no-slab-calib, so no calibration to check"; exit 2; }
[ -s ../oracle/c183.fb1 ] || { echo "calibcheck: no ../oracle/c183.fb1 (see the oracle manifest)"; exit 2; }
O=${OUT:-$(mktemp -d)}; mkdir -p "$O"
# --no-tuned: a saved entry can pin --slab-j, which would decline calibration
# and make every assertion below vacuous. Every timing gate in this tree does
# the same (see tunedgate.sh), and XDG_CONFIG_HOME is belt and braces for the
# case where --no-tuned is itself what regressed.
XDG_CONFIG_HOME=/nonexistent
export XDG_CONFIG_HOME
JOB="--pipeline --cofactor --no-tuned --poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --qrange 120000000: --nq $NQ"
checks=0; fails=0
ok()  { checks=$((checks + 1)); echo "  ok   $*"; }
bad() { checks=$((checks + 1)); fails=$((fails + 1)); echo "  FAIL $*"; }
cnt() { grep -c -- "$2" "$O/$1.out"; }
run() {
  nm=$1; shift
  # shellcheck disable=SC2086
  "$BENCH" $JOB "$@" --relations "$O/$nm.rel" > "$O/$nm.out" 2>&1; rc=$?
  [ $rc -eq 0 ] && ok "$nm: exit 0, $(wc -l < "$O/$nm.rel") relations" ||
      bad "$nm: bench exited $rc (see $O/$nm.out)"
}

echo "== calibrated (the default)"
run calib
n=$(cnt calib '^  slab calibration: walking down'); [ "$n" = 1 ] && ok "calib: one walk" || bad "calib: $n walks, want 1"
n=$(grep -cE '^  slab calibration: (keeping|[0-9]+ rows/slab)' "$O/calib.out")
[ "$n" = 1 ] && ok "calib: one result line" || bad "calib: $n result lines, want 1"
N=$(sed -n 's/^slab-calib: \([0-9][0-9]*\) rows\/slab$/\1/p' "$O/calib.out")
[ "$(echo "$N" | grep -c .)" = 1 ] && ok "calib: one slab-calib line, $N rows/slab" ||
    bad "calib: slab-calib lines: '$N', want exactly one"
n=$(cnt calib '^=== pipeline:'); [ "$n" = 1 ] && ok "calib: one pipeline banner (probes silent)" ||
    bad "calib: $n pipeline banners, want 1 -- a probe band is printing on stdout"
n=$(cnt calib '^ *--- band of'); [ "$n" = 1 ] && ok "calib: one band summary" ||
    bad "calib: $n band summaries, want 1"
NS=$(sed -n 's/^tuned-plan: \([0-9][0-9]*\) slab.*/\1/p' "$O/calib.out" | head -1)
JR=$(sed -n 's/^  j-slabbing: [0-9]* slabs*, up to \([0-9][0-9]*\) rows\/slab.*/\1/p' "$O/calib.out" | head -1)
if grep -q '^  slab calibration: keeping' "$O/calib.out"; then
  # The default kept: a one-slab plan prints no j-slabbing line at all, and
  # a multi-slab default must not claim to have been measured.
  hasm=$(cnt calib 'measured on this card at startup')
  [ "$hasm" = 0 ] && ok "calib: default kept, and not reported as measured" ||
      bad "calib: default kept, but the j-slabbing line says measured"
else
  [ "$JR" = "$N" ] && ok "calib: the band runs the reported plan ($JR rows/slab)" ||
      bad "calib: slab-calib says $N rows/slab, the band ran ${JR:-?}"
  grep -q 'measured on this card at startup' "$O/calib.out" &&
      ok "calib: the j-slabbing line says the plan was measured" ||
      bad "calib: the j-slabbing line does not say the plan was measured"
fi

echo "== --no-slab-calib"
run nocal --no-slab-calib
n=$(cnt nocal 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "nocal: no calibration" ||
    bad "nocal: $n calibration lines, want 0"

echo "== --slab-j at the calibrated plan"
if [ -n "$N" ]; then
  run pinned --slab-j "$N"
  n=$(cnt pinned 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "pinned: no calibration" ||
      bad "pinned: $n calibration lines, want 0"
  NP=$(sed -n 's/^tuned-plan: \([0-9][0-9]*\) slab.*/\1/p' "$O/pinned.out" | head -1)
  [ -n "$NS" ] && [ "$NP" = "$NS" ] && ok "pinned: the same plan as calib ($NS slabs per q)" ||
      bad "pinned: ${NP:-?} slabs per q, calib ran ${NS:-?}"
else
  bad "pinned: no calibrated plan to pin"
fi

echo "== --slab-j off the calibrated plan"
run other --slab-j 2048
n=$(cnt other 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "other: no calibration" ||
    bad "other: $n calibration lines, want 0"

echo "== relations"
for nm in nocal pinned other; do
  [ -f "$O/$nm.rel" ] || continue
  cmp -s "$O/calib.rel" "$O/$nm.rel" && ok "$nm: relations identical to calib's" ||
      bad "$nm: relations DIFFER from calib's"
done

# ---------------------------------------------------------------------------
# What a muted probe must NOT leak into the real band. Every check below is
# here because a code review found the defect AFTER this gate passed 17 of 17:
# muting stdout is not the same as leaving no trace, and this gate only ever
# looked at stdout. See work/port-r83/PORT_NOTES.md.
echo "== what a probe must not leak"

# The run log. A probe band runs the whole configuration-note path, and those
# notes went through runlog_note, which did not consult runlog_quiet. Left
# live they describe a slab plan only the probe ran, in the file an operator
# reads a week later, with nothing marking them as a probe's.
"$BENCH" $JOB --log "$O/calib.log" --relations "$O/clog.rel" > "$O/clog.out" 2>&1
"$BENCH" $JOB --no-slab-calib --log "$O/nocal.log" --relations "$O/nlog.rel" > "$O/nlog.out" 2>&1
for key in bucket q-pipeline; do
    a=$(grep -c "^# *$key" "$O/calib.log" 2>/dev/null || true)
    b=$(grep -c "^# *$key" "$O/nocal.log" 2>/dev/null || true)
    [ "$a" = "$b" ] && ok "log: '$key' notes $a, same as --no-slab-calib" ||
        bad "log: '$key' notes $a with calibration vs $b without -- probe notes leaked"
done
cmp -s "$O/clog.rel" "$O/nlog.rel" && ok "log: relations identical across the two" ||
    bad "log: relations DIFFER between the logged runs"

# norm_verbose. run_pipeline_impl clears it after the first completed q and
# never restores it, so the FIRST probe spent the real band's norm dump into
# /dev/null. Counted rather than matched: it is the SAME band either way.
a=$(grep -c '^  norm setup:' "$O/clog.out" 2>/dev/null || true)
b=$(grep -c '^  norm setup:' "$O/nlog.out" 2>/dev/null || true)
[ "$a" = "$b" ] && [ "$a" != "0" ] &&
    ok "stdout: $a 'norm setup' blocks, same as --no-slab-calib" ||
    bad "stdout: $a 'norm setup' blocks with calibration vs $b without"

# A one-q probe is the configuration measured to rank the rungs BACKWARDS
# (SLABCAL_PROBE_Q), so calibration must decline rather than measure in it.
"$BENCH" --pipeline --cofactor --no-tuned --poly ../oracle/input.job \
    --fb1 ../oracle/c183.fb1 --logI 15 --qrange 120000000: --nq 1 \
    --relations "$O/nq1.rel" > "$O/nq1.out" 2>&1
n=$(grep -cE 'slab calibration|^slab-calib:' "$O/nq1.out" 2>/dev/null || true)
[ "$n" = 0 ] && ok "nq1: calibration declines a one-q band" ||
    bad "nq1: $n calibration lines on a one-q band, want 0 (it ranks backwards there)"

# A closed single-q range made the probe's own generator be created with
# qmin > qmax, which printed sqgen's refusal once per rung on stderr (measured:
# 7 lines). q=120000007 NOT a round number on purpose -- it has to be a real
# special-q for this poly, or the band is empty, calibration declines on the
# !nq guard and the check passes without testing anything. The first version
# of this check used 120000000 and was vacuous for exactly that reason.
"$BENCH" --pipeline --cofactor --no-tuned --poly ../oracle/input.job \
    --fb1 ../oracle/c183.fb1 --qrange 120000007:120000007 --logI 15 --nq 4 \
    --relations "$O/q1.rel" > "$O/q1.out" 2>&1
n=$(grep -c 'q range must lie in' "$O/q1.out" 2>/dev/null || true)
[ "$n" = 0 ] && ok "qq: no sqgen refusal on a closed single-q range" ||
    bad "qq: $n 'q range must lie in' lines -- the probe generator took the run's qmax"

echo "calibcheck: $((checks - fails)) of $checks checks passed${OUT:+ (runs in $O)}"
[ -n "${OUT:-}" ] || rm -rf "$O"
[ $fails -eq 0 ]
