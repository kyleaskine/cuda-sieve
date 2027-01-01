#!/bin/sh
# symcheck.sh -- CPU-only gate for the --sym machinery (sym.c), needing no
# GPU and no job data beyond oracle/sym/.
#
# WHAT IS ACTUALLY AT RISK.  --sym hands a FOLLOWER special-q the orbit
# leader's reduced basis with the symmetry applied, M o P, instead of the
# basis qlat_build would reduce for it.  If that is not a basis of the
# follower's own q-lattice, every relation the band reports from that q is
# wrong -- and it is wrong quietly, because the relations still look like
# relations.  So this gate does not take sym_map_qlat's word for it: for
# every (q, rho) of every symmetric job and every symmetry that job has, it
# re-derives, from the determinant and the congruence a == rho*b (mod q),
# that the mapped basis spans the image lattice, and then asserts that it
# equals qlat_build's own reduction of that lattice up to the sign and swap
# a Gauss reduction is canonical only up to.
#
# It also pins the three things around that:
#   * poly_symmetry agrees with an independent even/reciprocal test on the
#     same file, on all fourteen jobs AND on the two non-symmetric ones --
#     a detector that says "symmetric" about input.job would put the whole
#     band on a shared sieve that does not exist;
#   * the orbit grouping is a partition: each root appears once, and every
#     follower's recorded map really does carry its leader's root to it;
#   * THE CONTROL.  The same run with the image root perturbed by one must
#     refuse every single basis.  Without it a sym_map_qlat that returned 0
#     unconditionally would pass every assertion above.
#
# And the RESUME CONTRACT, which is about the q SOURCE rather than the
# lattice: a checkpoint names the pair the band would have sieved next, and
# bench_main resumes by winding a fresh generator forward to it.  That is
# sound only while the band emits the stream its source produces.  It did
# not -- the orbit grouping was done in the sieve loop, above the source --
# so a resumed band skipped or repeated special-q, silently, with exit 0.
# The control here is exactly that old arrangement and must fail.
set -u
B=${BENCH_DIR:-.}
O=${ORACLE:-../oracle/sym}
SC=$B/symcheck
QMIN=${QMIN:-2000000}
QMAX=${QMAX:-2060000}
fail=0
pass=0

[ -x "$SC" ] || { echo "symcheck not built -- run: make symcheck"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 needed for symroots.py"; exit 1; }

ok()   { pass=$((pass+1)); printf 'PASS  %s\n' "$1"; }
bad()  { fail=$((fail+1)); printf 'FAIL  %s\n' "$1"; }

# mktemp, not a predictable name built from the PID: such a name in a
# world-writable directory follows a pre-planted symlink and truncates
# whatever it points at with the invoking user's privileges. The trap also
# means the `bad ... continue` paths below stop leaving the file behind.
QRHO=$(mktemp "${TMPDIR:-/tmp}/symck.XXXXXXXX") || { echo "mktemp failed"; exit 1; }
trap 'rm -f "$QRHO"' EXIT INT TERM

echo "---- detection: poly_symmetry against the file's own coefficients ----"
# Every job in oracle/sym is symmetric by construction, and the two ordinary
# oracle jobs are not.  symcheck cross-checks its own poly_is_even /
# poly_is_reciprocal against poly_symmetry and says so in one line.
ndet=0
for f in "$O"/*.job ../oracle/input.job ../oracle/c143.job; do
    [ -f "$f" ] || continue
    ndet=$((ndet + 1))
    line=$(echo | "$SC" "$f" 13 8192 map 2>&1 | grep -m1 "poly_symmetry:")
    case "$line" in
        *"poly_symmetry:"*) ;;
        *) bad "$(basename "$f"): no detection line"; continue;;
    esac
    case "$line" in
        *DISAGREE*|*disagree*) bad "$(basename "$f"): $line"; continue;;
    esac
    printf '      %-18s %s\n' "$(basename "$f")" "${line#*poly_symmetry: }"
done
# A LOOP THAT SKIPPED EVERY FILE MUST NOT REPORT PASS: oracle/sym is
# untracked, so a fresh clone can have none of it and the glob stays literal.
if [ "$ndet" -eq 0 ]; then
    bad "detection tested NOTHING: no job file was readable (is $O/ present?)"
else
    ok "poly_symmetry agrees with the independent test on all $ndet job files"
fi

echo
echo "---- the mapped basis really is a reduced basis of the image lattice ----"
tot=0
nmap=0
for j in sym4e sym4r sym4er sym6e sym6r sym8er; do
    [ -f "$O/$j.job" ] || { echo "      $j.job missing -- skipped"; continue; }
    nmap=$((nmap + 1))
    python3 "$O/symroots.py" "$O/$j.job" "$QMIN" "$QMAX" > "$QRHO" 2>/dev/null
    [ -s "$QRHO" ] || { bad "$j: symroots.py produced no (q,rho)"; continue; }
    out=$("$SC" "$O/$j.job" 13 8192 map < "$QRHO" 2>&1)
    n=$(echo "$out"  | grep -oE "^ *[0-9]+ mapped bases" | grep -oE "[0-9]+")
    nb=$(echo "$out" | grep -oE "^ *[0-9]+ +not a basis" | grep -oE "[0-9]+")
    nr=$(echo "$out" | grep -oE "^ *[0-9]+ +refused by" | grep -oE "[0-9]+")
    nu=$(echo "$out" | grep -oE "^ *[0-9]+ +not equal" | grep -oE "[0-9]+")
    ng=$(echo "$out" | grep -oE "^ *[0-9]+ +orbit groupings wrong" | grep -oE "[0-9]+")
    printf '      %-8s %7s mapped   not-a-basis %s   refused %s   unreduced %s   grouping %s\n' \
        "$j" "${n:-?}" "${nb:-?}" "${nr:-?}" "${nu:-?}" "${ng:-?}"
    # A COUNT OF ZERO IS NOT A PASS: a run that mapped nothing has nothing to
    # say, and that is how a vacuous gate reads.
    if [ "${n:-0}" -gt 0 ] && [ "${nb:-1}" -eq 0 ] && [ "${nr:-1}" -eq 0 ] \
       && [ "${nu:-1}" -eq 0 ] && [ "${ng:-1}" -eq 0 ]; then
        tot=$((tot + n))
    else
        bad "$j: the mapped bases are not all reduced bases of the image lattice"
        echo "$out" | sed 's/^/        /'
    fi
    rm -f "$QRHO"
done
if [ "$nmap" -eq 0 ]; then
    bad "the mapped-basis arm tested NOTHING: no job file was readable"
elif [ "$tot" -gt 0 ]; then
    ok "$tot mapped bases, every one a reduced basis of its image lattice"
fi

echo
echo "---- THE CONTROL: the same run against the WRONG image root ----"
# Perturbing the image root by one leaves the basis untouched and the lattice
# different, so every single map must be refused.  If this passes, the
# congruence check above is not testing anything.
python3 "$O/symroots.py" "$O/sym4er.job" "$QMIN" "$QMAX" > "$QRHO" 2>/dev/null
out=$("$SC" "$O/sym4er.job" 13 8192 map control < "$QRHO" 2>&1)
rm -f "$QRHO"
cn=$(echo "$out" | grep -oE "^ *[0-9]+ mapped bases" | grep -oE "[0-9]+")
# "refused by sym_map_qlat", NOT "not a basis": a perturbed root is refused by
# sym_map_qlat's own congruence test before symcheck's independent
# re-derivation ever sees the basis, so the two counters move in different
# columns.  Reading the wrong one reported `0 refused` about a control that
# had in fact refused all 12240 -- and failed the gate, which is the only
# reason it was noticed.
cb=$(echo "$out" | grep -oE "^ *[0-9]+ +refused by" | grep -oE "[0-9]+")
printf '      sym4er   %s mapped   %s refused\n' "${cn:-?}" "${cb:-?}"
if [ "${cn:-0}" -gt 0 ] && [ "${cb:-0}" -eq "${cn:-0}" ]; then
    ok "the control refuses all ${cb} -- the basis check is live"
else
    bad "the control did NOT refuse every basis; the checks above prove nothing"
fi

echo
echo "---- the resume contract: the band emits the stream its SOURCE makes ----"
# For every selection the generator produces, wind a fresh generator to it
# exactly as bench_main's resume does and require the rest of the stream to
# follow unchanged.  `moved` is how many positions the grouping actually
# reorders: zero there means the run exercised nothing, which is how this
# gate would read if the grouping were deleted outright.
rstart=$fail
nres=0
for j in sym4e sym4r sym4er sym6e sym6r sym8er; do
    [ -f "$O/$j.job" ] || { echo "      $j.job missing -- skipped"; continue; }
    nres=$((nres + 1))
    out=$("$SC" "$O/$j.job" "$QMIN" 400 resume 2>&1)
    mv=$(echo "$out" | grep -oE "[0-9]+ moved"            | grep -oE "^[0-9]+")
    nb=$(echo "$out" | grep -oE "^ *[0-9]+ resume points"  | grep -oE "[0-9]+")
    qm=$(echo "$out" | grep -oE "^ *[0-9]+ of [0-9]+ --qlist" | grep -oE "^ *[0-9]+")
    printf '      %-8s %4s of 400 moved, %s resume points wrong, %s --qlist entries disagree\n' \
        "$j" "${mv:-?}" "${nb:-?}" "${qm:-?}"
    if [ "${mv:-0}" -eq 0 ]; then
        bad "$j: the grouping moved nothing, so this tested nothing"
    elif [ "${nb:-1}" -ne 0 ]; then
        bad "$j: $nb resume points land on a different stream"
    elif [ "${qm:-1}" -ne 0 ]; then
        # The two q sources must produce ONE order: a --qlist is grouped by
        # sym_group_qlist and a --qrange by the generator, and a checkpoint
        # has to mean the same thing in both.
        bad "$j: $qm --qlist entries group differently from the generator"
    fi
done
# THIS ARM'S OWN RESULT, not the global one: testing $fail let an EARLIER
# arm's failure suppress this PASS, and let this arm pass when every job file
# was skipped.
if [ "$nres" -eq 0 ]; then
    bad "the resume arm tested NOTHING: no job file was readable"
elif [ "$fail" -eq "$rstart" ]; then
    ok "every resume point reproduces the band's own stream ($nres jobs)"
fi

echo
echo "---- THE CONTROL: an UNGROUPED wind against a grouped stream ----"
# Precisely the bug: the wind walks plain root order while the band emits
# orbit order.  Every resume point must come out wrong.
out=$("$SC" "$O/sym4er.job" "$QMIN" 400 resume control 2>&1)
cm=$(echo "$out" | grep -oE "[0-9]+ moved"            | grep -oE "^[0-9]+")
cb=$(echo "$out" | grep -oE "^ *[0-9]+ resume points" | grep -oE "[0-9]+")
printf '      sym4er   %s moved, %s resume points wrong\n' "${cm:-?}" "${cb:-?}"
if [ "${cm:-0}" -gt 0 ] && [ "${cb:-0}" -gt 0 ]; then
    ok "the ungrouped wind gets ${cb} of 400 wrong -- the contract check is live"
else
    bad "the ungrouped wind agreed; the resume check above proves nothing"
fi

echo
echo "$pass PASS, $fail FAIL"
[ "$fail" -eq 0 ] || exit 1
exit 0
