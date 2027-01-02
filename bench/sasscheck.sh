#!/bin/sh
# Prove a host-side change altered NO kernel code: compare cuobjdump -sass of a
# reference binary against a freshly built one. Valid because SASS is
# reproducible here even though the binary hash is not (verified by
# work/symwalk/sassgate.sh: two builds of untouched source, binaries differed,
# SASS hash identical across 1,123,755 lines). Stronger than abcheck for this
# purpose: it covers every kernel in the binary, including ones no gate job
# launches. Re-validate after a toolkit change.
#
#   usage: sasscheck.sh <reference-binary> [candidate-binary, default ./bench]
set -e
REF=$1; NEW=${2:-./bench}
[ -n "$REF" ] || { echo "usage: sasscheck.sh <ref-binary> [new-binary]"; exit 2; }
for f in "$REF" "$NEW"; do [ -f "$f" ] || { echo "FAIL: no such binary: $f"; exit 1; }; done
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
# stderr goes to its OWN file, never into the hashed text: a diagnostic that
# differs between the two binaries (a warning, a path) would otherwise land in
# the dump and be reported as "a kernel changed" when no kernel changed.
cuobjdump -sass "$REF" > "$T/ref.sass" 2> "$T/ref.err"
cuobjdump -sass "$NEW" > "$T/new.sass" 2> "$T/new.err"
for f in ref new; do
    [ -s "$T/$f.err" ] && { echo "FAIL: cuobjdump wrote to stderr for $f:";
                            head -3 "$T/$f.err"; exit 1; }
done
# Same architectures, or the comparison is meaningless: local builds are
# GPU_ARCH=120 while an archived reference may be fat, and the arch sections
# alone would then differ with every kernel byte-identical.
ra=$(grep -oE 'code for sm_[0-9]+' "$T/ref.sass" | sort -u | tr '\n' ' ')
na=$(grep -oE 'code for sm_[0-9]+' "$T/new.sass" | sort -u | tr '\n' ' ')
[ "$ra" = "$na" ] || { echo "FAIL: different architecture sets, not comparable";
                       echo "  ref: $ra"; echo "  new: $na"; exit 1; }
printf 'arch %s\n' "$ra"
rh=$(sha256sum "$T/ref.sass" | cut -d' ' -f1)
nh=$(sha256sum "$T/new.sass" | cut -d' ' -f1)
rl=$(wc -l < "$T/ref.sass"); nl=$(wc -l < "$T/new.sass")
printf 'ref %s  %s lines  %s\n' "$(basename "$REF")" "$rl" "$(echo "$rh" | cut -c1-16)"
printf 'new %s  %s lines  %s\n' "$(basename "$NEW")" "$nl" "$(echo "$nh" | cut -c1-16)"
# A dump that is empty or tiny would make a bogus "match"; demand real content.
[ "$rl" -gt 100000 ] || { echo "FAIL: reference dump implausibly short ($rl lines)"; exit 1; }
if [ "$rh" = "$nh" ]; then
    echo "sasscheck: SASS IDENTICAL -- no kernel code changed"; exit 0
fi
echo "sasscheck: SASS DIFFERS -- a kernel changed; first differences:"
diff "$T/ref.sass" "$T/new.sass" | head -20
echo "--- differing lines: $(diff "$T/ref.sass" "$T/new.sass" | grep -c '^[<>]') ---"
exit 1
