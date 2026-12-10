#!/bin/bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd); export REPO
# Build polyselect_ropt_gpu: CADO's polyselect_ropt with stage 2 (1D root sieve) and the
# tuning-stage alpha/MurphyE moved to CUDA, from hakancet27-dotcom/gnfs-gpu-lab (LGPL-2.1+,
# src/gpu_ropt/), ported onto our CADO checkout (third_party/cado-nfs, 692ecb7).
# The CADO build tree is not modified: the side binary links CADO's existing objects with
# a replacement ropt_stage2 object.
#
# Port = our ropt_stage2.cpp lines 1-855 (unchanged) + their extra includes + their lines
# 867-1734 (GPU helpers, rootsieve_one_sublattice, ropt_stage2), with their one exit(1)
# turned back into CADO's cado::error throw. Their lines 1-866 differ from ours only in
# error handling (exit vs throw), so nothing of ours is dropped.
#
# usage: build.sh [sm_XX]   (default sm_86, RTX 3070)
set -euo pipefail
ARCH=${1:-sm_86}
ROOT=$REPO
UP_URL=https://github.com/hakancet27-dotcom/gnfs-gpu-lab.git
UP_COMMIT=52c4284
UP=$ROOT/third_party/src/gnfs-gpu-lab          # git-ignored, like the other third_party sources
W=$ROOT/third_party/work/gpu_ropt
C=$ROOT/third_party/cado-nfs
P=$C/build/local/polyselect
S=$C/polyselect/ropt_stage2.cpp

if [ ! -d "$UP/.git" ]; then git clone -q "$UP_URL" "$UP"; fi
git -C "$UP" checkout -q "$UP_COMMIT"
X=$UP/src/gpu_ropt

# The splice points must still be where the port expects them.
[ "$(sed -n 855p "$S")" = "}" ] || { echo "our ropt_stage2.cpp changed: line 855 is not the end of rootsieve_one_block" >&2; exit 1; }
[ "$(sed -n 866p "$X/ropt_stage2_gpu.cpp")" = "}" ] || { echo "upstream ropt_stage2_gpu.cpp changed" >&2; exit 1; }

mkdir -p "$W/src" "$W/obj"
cp "$X"/gpu_ropt_sieve.{cu,h} "$X"/gpu_ropt_murphy.{cu,h} "$W/src/"
{
  sed -n 1,25p "$S"
  printf '%s\n' '#include <mutex>' '#include "gpu_ropt_murphy.h"' '#include "murphyE.hpp"' \
                '#include "polyselect_norms.hpp"' '#include "polyselect_alpha.h"' '#include "rootfinder.h"'
  sed -n 26,855p "$S"
  sed -n 867,1734p "$X/ropt_stage2_gpu.cpp"
} > "$W/src/ropt_stage2_gpu.cpp"
python3 -I - "$W/src/ropt_stage2_gpu.cpp" <<'EOF'
import sys
p = sys.argv[1]; t = open(p).read()
old = '''    fprintf (stderr, "Error: Amax - Amin + 1 = %lu is too long. "
             "This happend when A is too large while B is "
             "too small. Ropt doesn't support this yet.\\n",
             s2param.Amax - s2param.Amin + 1);
    exit(1);'''
new = '''    throw cado::error("Error: Amax - Amin + 1 = {} is too long. This happend when A is too large while B is too small. Ropt doesn't support this yet.",
            s2param.Amax - s2param.Amin + 1);'''
assert t.count(old) == 1, 'exit(1) block not found'
open(p, 'w').write(t.replace(old, new))
EOF

CUDA=$(dirname "$(dirname "$(command -v nvcc)")")
INC="-I$ROOT/third_party/prefix/include -I$C/. -I$C/utils -I$C/utils/embedded -I$C/build/local -I$C/gf2x -I$C/build/local/gf2x -I$C/polyselect -I$W/src -I$CUDA/include"
# CADO's own CXX flags for this target (build/local/polyselect/CMakeFiles/polyselect_ropt.dir/flags.make)
FL="-Werror=extra -Werror=all -std=gnu++20 -Wno-c++11-compat -Wall -Wextra -O2 -Wno-stringop-overflow -Wno-literal-suffix -msse3 -mssse3 -msse4.1 -mpopcnt -mavx -mpclmul -mavx2 -fopenmp"
cd "$W/obj"
c++ $FL $INC -c "$W/src/ropt_stage2_gpu.cpp" -o ropt_stage2_gpu.o
for f in gpu_ropt_sieve gpu_ropt_murphy; do
  nvcc -O3 -std=c++17 -arch="$ARCH" -I"$W/src" -c "$W/src/$f.cu" -o $f.o
done
OBJS=$(tr ' ' '\n' < "$P/CMakeFiles/polyselect_ropt.dir/link.txt" | grep '\.o$' | grep -v 'ropt_stage2.cpp.o' | sed "s|^|$P/|")
c++ -export-dynamic -O2 -fopenmp $OBJS ropt_stage2_gpu.o gpu_ropt_sieve.o gpu_ropt_murphy.o \
    -o "$W/polyselect_ropt_gpu" \
    -L"$ROOT/third_party/prefix/lib" -Wl,-rpath,"$ROOT/third_party/prefix/lib" \
    "$P/libpolyselect_common.a" "$C/build/local/utils/libutils.a" \
    -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcudart -lgomp -lpthread -lgmp -lm
echo "built $W/polyselect_ropt_gpu ($ARCH, upstream $UP_COMMIT)"
