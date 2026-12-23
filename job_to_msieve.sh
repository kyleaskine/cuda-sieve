#!/usr/bin/env bash
# Create the msieve input files used by the post-processing steps.

set -euo pipefail

usage() {
    echo "Usage: $0 [--force] JOB_FILE [OUTPUT_DIR]" >&2
    echo "       writes msieve.fb and worktodo.ini, and copies msieve.dat" >&2
    echo "       from the job file's directory when present. An existing" >&2
    echo "       OUTPUT_DIR/msieve.dat is kept unless --force is given." >&2
    exit 2
}

force=0
if [[ ${1:-} == --force ]]; then force=1; shift; fi
[[ $# -ge 1 && $# -le 2 ]] || usage

job=$1
[[ -f "$job" ]] || { echo "error: job file not found: $job" >&2; exit 1; }

job_dir=$(cd "$(dirname "$job")" && pwd)
job_file=$(basename "$job")
out_dir=${2:-$job_dir}
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

# Read one key/value pair from the GGNFS job format. Values are kept as
# strings so that the large decimal N is not rounded by shell arithmetic.
# Matches "key: value" AND "key:value" -- poly.c's parser accepts both (fbtest's
# own good cases use "c0:-1"), and the old pattern, which compared $1 to
# "key:", matched only the spaced form. A file written as "c3:18" then had
# read_key fail, the caller substituted 0, and msieve.fb silently described a
# DIFFERENT POLYNOMIAL than the job: every relation still verifies against the
# siever's own polynomial, and nothing notices until the linear algebra yields
# only trivial dependencies. Exit 1 means the key is absent (a coefficient may
# legitimately be), exit 2 that the line is there but carries no value, which
# is always an error.
read_key() {
    local key=$1
    awk -v wanted="$key" '
        {
            line = $0
            sub(/\r$/, "", line)   # CRLF job files are normal -- oracle/AS276.job is one
            sub(/#.*/, "", line)
            if (match(line, /^[ \t]*[A-Za-z_][A-Za-z_0-9]*[ \t]*:/)) {
                k = substr(line, RSTART, RLENGTH)
                sub(/[ \t]*:$/, "", k)
                sub(/^[ \t]*/, "", k)
                if (k == wanted) {
                    v = substr(line, RSTART + RLENGTH)
                    sub(/^[ \t]+/, "", v)
                    sub(/[ \t]+$/, "", v)
                    # found BEFORE the empty-value exit: awk runs the END
                    # block on the way out of exit, and the test there for
                    # an unset found would otherwise overwrite status 2 with
                    # 1 -- turning "present but empty" into "absent", which
                    # the caller treats as a legitimate zero.
                    found = 1
                    if (v == "") exit 2
                    print v
                    exit
                }
            }
        }
        END { if (!found) exit 1 }
    ' "$job"
}

# read_key, but an empty value is fatal rather than "absent".
read_key_strict() {
    local key=$1 out rc
    out=$(read_key "$key"); rc=$?
    if [[ $rc -eq 2 ]]; then
        echo "error: '$key:' in $job_file has no value" >&2
        exit 1
    fi
    printf '%s' "$out"
    return $rc
}

required=(n skew Y0 Y1 rlim alim lpbr lpba)
declare -A value
for key in "${required[@]}"; do
    value[$key]=$(read_key_strict "$key") || {
        echo "error: missing '$key:' in $job_file" >&2
        exit 1
    }
done

degree=$(awk '
    {
        line = $0
        sub(/\r$/, "", line)
        sub(/#.*/, "", line)
        if (match(line, /^[ \t]*c[0-9]+[ \t]*:/)) {
            k = substr(line, RSTART, RLENGTH)
            sub(/[ \t]*:$/, "", k)
            sub(/^[ \t]*c/, "", k)
            coeff_index = k + 0
            if (!found || coeff_index > degree) degree = coeff_index
            found = 1
        }
    }
    END { if (found) print degree; else exit 1 }
' "$job") || {
    echo "error: no polynomial coefficients (cN:) found in $job_file" >&2
    exit 1
}

is_nonnegative_integer() {
    [[ $1 =~ ^[0-9]+$ ]]
}

# msieve's square-root phase (-nc3) stops with "cannot handle negative leading
# algebraic polynomial coefficient" (gnfs/sqrt/sqrt.c) AND EXITS 0, so the only
# sign of it is that no dependency ever yields a factor -- a job can sieve to
# completion, filter, solve the matrix, and then end with "sieve more" for a
# reason more relations cannot fix.
#
# -F has the same roots modulo every prime, the same number field and the same
# smooth values (only the sign of F(a, b) changes), so when the leading
# coefficient is negative every A0..Ad is written with the opposite sign and
# R0/R1 are left alone. The job file, the relations, filtering and the
# dependencies are unaffected and valid for either sign. An msieve.fb written
# earlier with the negative sign is repaired by negating its A lines by hand
# and rerunning -nc3 on the existing dependencies.
#
# Negation is done on the decimal string: coefficients run past 64 bits, so
# shell arithmetic would silently wrap them.
# A leading '+' is legal (poly.c's parser accepts one), so it must be dropped
# rather than carried: "+10" negated by prepending '-' would emit "A0 -+10",
# which msieve cannot read. Zero negates to zero in every spelling.
negate_decimal() {
    local v=$1 sign= digits=$1
    case $v in
        -*) sign=-; digits=${v#-} ;;
        +*) sign=+; digits=${v#+} ;;
    esac
    if [[ -z $digits || $digits =~ ^0+$ ]]; then
        printf '0'
    elif [[ $sign == - ]]; then
        printf '%s' "$digits"
    else
        printf -- '-%s' "$digits"
    fi
}

# The sign of the polynomial is decided by its highest NONZERO coefficient, not
# the highest index that happens to appear. A job padded with an explicit
# "c6: 0" above a negative c5 would otherwise be written unnegated -- which is
# precisely the failure this script exists to prevent -- and poly.c sets
# P->deg to the highest nonzero coefficient, so the two writers would disagree
# on the same file.
leading_nonzero_index() {
    local i
    for ((i = degree; i >= 0; --i)); do
        local c=${coeff[i]}
        c=${c#-}; c=${c#+}
        if [[ -n $c && ! $c =~ ^0+$ ]]; then
            printf '%s' "$i"
            return 0
        fi
    done
    return 1
}

for key in rlim alim lpbr lpba; do
    is_nonnegative_integer "${value[$key]}" || {
        echo "error: '$key:' must be a non-negative integer" >&2
        exit 1
    }
done

# Do decimal multiplication as strings so this stays exact beyond awk's
# floating-point integer range (and avoids bash's signed shift limit).
pow2() {
    awk -v exponent="$1" '
        function double_decimal(s,    i, digit, carry, out) {
            carry = 0
            out = ""
            for (i = length(s); i > 0; --i) {
                digit = (substr(s, i, 1) * 2) + carry
                out = (digit % 10) out
                carry = int(digit / 10)
            }
            return (carry ? carry : "") out
        }
        BEGIN {
            result = "1"
            for (i = 0; i < exponent; ++i) result = double_decimal(result)
            print result
        }
    '
}

# Read the coefficients once: the leading one decides the sign of all of them.
declare -a coeff
for ((i = 0; i <= degree; ++i)); do
    # Sparse jobs are valid: an OMITTED coefficient is zero. A coefficient that
    # is PRESENT but empty is not -- it would become a silent 0 in a .fb that
    # then describes a different polynomial than the job, and every relation
    # would still verify against the siever's own polynomial, so nothing
    # notices until the linear algebra yields only trivial dependencies.
    #
    # The status is read HERE, in the parent, and read_key is called rather
    # than read_key_strict: the latter's `exit 1` runs inside the command
    # substitution's SUBSHELL and cannot stop this script, so a bare
    # `|| coeff[i]=0` would swallow the fatal case into the silent one.
    # 1 = absent (a legitimate zero), 2 = present but empty (fatal).
    rc=0
    coeff[i]=$(read_key "c$i") || rc=$?
    if (( rc == 2 )); then
        echo "error: 'c$i:' in $job_file has no value" >&2
        exit 1
    elif (( rc != 0 )); then
        coeff[i]=0
    fi
done
lead_idx=$(leading_nonzero_index) || {
    echo "error: every polynomial coefficient in $job_file is zero" >&2
    exit 1
}
negate_alg=0
if [[ ${coeff[lead_idx]} == -* ]]; then
    negate_alg=1
    echo "note: c$lead_idx (the highest nonzero coefficient) is negative, so" >&2
    echo "      msieve.fb's A0..A$degree are written negated (msieve -nc3" >&2
    echo "      refuses a negative leading algebraic coefficient); same number" >&2
    echo "      field, relations unaffected." >&2
fi

sr_lpmax=$(pow2 "${value[lpbr]}")
sa_lpmax=$(pow2 "${value[lpba]}")
fb_tmp=$(mktemp "$out_dir/.msieve.fb.XXXXXX")
ini_tmp=$(mktemp "$out_dir/.worktodo.ini.XXXXXX")
cleanup() { rm -f "$fb_tmp" "$ini_tmp"; }
trap cleanup EXIT

{
    printf 'N %s\n' "${value[n]}"
    printf 'SKEW %s\n' "${value[skew]}"
    printf 'R0 %s\n' "${value[Y0]}"
    printf 'R1 %s\n' "${value[Y1]}"
    # A0..A<highest NONZERO>, not A0..A<highest index present>: autoparam.c
    # writes the same file and loops to P->deg, which poly.c sets to the
    # highest nonzero coefficient. A job padded with an explicit "c6: 0"
    # above a nonzero c5 would otherwise get a trailing "A6 0" from this
    # writer and not from that one -- two .fb files for one job, and msieve
    # may take the degree from the highest A index.
    for ((i = 0; i <= lead_idx; ++i)); do
        if ((negate_alg)); then
            printf 'A%s %s\n' "$i" "$(negate_decimal "${coeff[i]}")"
        else
            printf 'A%s %s\n' "$i" "${coeff[i]}"
        fi
    done
    printf 'FRMAX %s\n' "${value[rlim]}"
    printf 'FAMAX %s\n' "${value[alim]}"
    printf 'SRLPMAX %s\n' "$sr_lpmax"
    printf 'SALPMAX %s\n' "$sa_lpmax"
} > "$fb_tmp"
printf '%s\n' "${value[n]}" > "$ini_tmp"

mv "$fb_tmp" "$out_dir/msieve.fb"
mv "$ini_tmp" "$out_dir/worktodo.ini"
trap - EXIT
echo "wrote $out_dir/msieve.fb"
echo "wrote $out_dir/worktodo.ini"

# Relations live next to the job file. Skip when the output directory is
# the same place, since cp refuses to copy a file onto itself.
dat_src="$job_dir/msieve.dat"
if [[ "$job_dir" == "$out_dir" ]]; then
    :
elif [[ -e "$out_dir/msieve.dat" && $force -eq 0 ]]; then
    echo "warning: $out_dir/msieve.dat exists; not overwritten (use --force)" >&2
elif [[ -f "$dat_src" ]]; then
    echo "copying $(du -h "$dat_src" | cut -f1) $dat_src ..."
    dat_tmp=$(mktemp "$out_dir/.msieve.dat.XXXXXX")
    trap 'rm -f "$dat_tmp"' EXIT
    cp "$dat_src" "$dat_tmp"
    mv "$dat_tmp" "$out_dir/msieve.dat"
    trap - EXIT
    echo "copied $out_dir/msieve.dat"
else
    echo "warning: $dat_src not found; msieve.dat not copied" >&2
fi
