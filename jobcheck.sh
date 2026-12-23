#!/bin/sh
# jobcheck.sh -- identity and refusal gate for job_to_msieve.sh.
#
#   sh jobcheck.sh
#
# WHY THIS EXISTS. This script writes the polynomial msieve post-processes
# with, and its failure mode is SILENT: a wrong A line still parses, every
# relation still verifies against the SIEVER's own polynomial, and nothing
# notices until the linear algebra yields only trivial dependencies -- hours
# or days later, with no error anywhere. On 2026-12-22 a coefficient key that
# was present but empty became "A2 0" with exit 0 and no message. Nothing in
# the tree covered this file, so nothing caught it.
#
# Every case below either pins the exact A lines or pins a refusal.
set -u
T=$(mktemp -d); fails=0; n=0
ok()  { n=$((n+1)); printf 'PASS   %s\n' "$1"; }
bad() { n=$((n+1)); printf 'FAIL   %-44s %s\n' "$1" "${2:-}"; fails=$((fails+1)); }
trap 'rm -rf "$T"' EXIT
SCRIPT=./job_to_msieve.sh
[ -r "$SCRIPT" ] || { echo "run from the repository root"; exit 2; }

mkjob() {   # mkjob FILE COEFF-LINES...
    f=$1; shift
    { echo "n: 1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139"
      echo "skew: 1.0"
      for c in "$@"; do echo "$c"; done
      echo "Y1: 1"; echo "Y0: -1000000"
      echo "rlim: 1000000"; echo "alim: 1000000"
      echo "lpbr: 26"; echo "lpba: 26"
      echo "mfbr: 52"; echo "mfba: 52"; } > "$f"
}
alines() {   # alines JOB -> the A lines, space separated, or empty on refusal
    d=$T/o$$; rm -rf "$d"; mkdir -p "$d"
    if bash "$SCRIPT" "$1" "$d" >"$T/log" 2>&1; then
        # LINE-WISE: flattening the file first lets "A5 12345" run on into
        # the FRMAX line that follows the coefficients.
        grep '^A[0-9]' "$d/msieve.fb" | tr '\n' ' '
    fi
}
expect() {   # expect LABEL JOB "A0 x A1 y ..."
    got=$(alines "$2"); want=$3
    got=$(printf '%s' "$got" | tr -s ' '); got=${got% }
    [ "$got" = "$want" ] && ok "$1" || bad "$1" "got [$got] want [$want]"
}
refuse() {   # refuse LABEL JOB SUBSTRING
    d=$T/r$$; rm -rf "$d"; mkdir -p "$d"
    if bash "$SCRIPT" "$2" "$d" >"$T/log" 2>&1; then
        bad "$1" "exit 0; it should have refused"
    elif grep -q "$3" "$T/log"; then ok "$1"
    else bad "$1" "refused, but not for '$3': $(head -1 "$T/log")"; fi
}

# 1. A present-but-EMPTY coefficient is fatal, never a silent zero.
mkjob "$T/empty.job" "c5: -12345" "c4: 100" "c3: 50" "c2:" "c1: 7" "c0: -3"
refuse "present but empty c2: refused, not silently 0" "$T/empty.job" "has no value"

# 2. An OMITTED coefficient is a legitimate zero.
mkjob "$T/sparse.job" "c5: -12345" "c4: 100" "c3: 50" "c1: 7" "c0: -3"
expect "omitted c2: is a legitimate 0" "$T/sparse.job" "A0 3 A1 -7 A2 0 A3 -50 A4 -100 A5 12345"

# 3. The sign is the highest NONZERO coefficient's, not the highest index
#    that appears, and the line count stops there too -- autoparam.c writes
#    the same file and loops to P->deg, the highest nonzero.
mkjob "$T/pad.job" "c6: 0" "c5: -12345" "c4: 100" "c3: 50" "c1: 7" "c0: -3"
expect "c6: 0 above a negative c5: negated, no A6" "$T/pad.job" "A0 3 A1 -7 A2 0 A3 -50 A4 -100 A5 12345"

# 4. A positive leading coefficient is left alone.
mkjob "$T/pos.job" "c5: 12345" "c4: -100" "c0: 3"
expect "positive leading c5: not negated" "$T/pos.job" "A0 3 A1 0 A2 0 A3 0 A4 -100 A5 12345"

# 5. A leading + sign is a sign, not a digit (it reached msieve.fb as "A0 -+10").
mkjob "$T/plus.job" "c5: -7" "c0: +10"
expect "leading + on a coefficient" "$T/plus.job" "A0 -10 A1 0 A2 0 A3 0 A4 0 A5 7"

# 6. Zero negates to zero in every spelling.
mkjob "$T/zed.job" "c5: -7" "c3: -0" "c2: +000" "c0: 0"
expect "-0 and +000 negate to 0" "$T/zed.job" "A0 0 A1 0 A2 0 A3 0 A4 0 A5 7"

# 7. No key may be read with "cN:v" spacing lost (c3:18 once became 0).
mkjob "$T/tight.job" "c5:-7" "c3:18" "c0:1"
expect "cN:v with no space" "$T/tight.job" "A0 -1 A1 0 A2 0 A3 -18 A4 0 A5 7"

# 8. CRLF job files are normal; oracle/AS276.job is one.
mkjob "$T/crlf.job" "c5: -7" "c0: 1"
sed -i 's/$/\r/' "$T/crlf.job"
expect "CRLF line endings" "$T/crlf.job" "A0 -1 A1 0 A2 0 A3 0 A4 0 A5 7"

# 9. An all-zero polynomial has no leading coefficient: refuse, do not divide
#    the job into a .fb that says nothing.
mkjob "$T/null.job" "c5: 0" "c0: 0"
refuse "every coefficient zero: refused" "$T/null.job" "zero"

# 10. The real jobs in the tree still convert.
for j in oracle/AS276.job oracle/c194.job oracle/c143.job oracle/c147.job; do
    [ -r "$j" ] || continue
    got=$(alines "$j")
    case "$got" in A0*) ok "converts: $j" ;; *) bad "converts: $j" "no A lines" ;; esac
done

echo
echo "jobcheck: $n checks, $fails failed"
[ "$fails" -eq 0 ]
