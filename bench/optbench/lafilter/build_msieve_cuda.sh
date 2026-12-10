#!/usr/bin/env bash
REPO=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)
# Recipe used for third_party/msieve-cuda (git-ignored): GPU block-Lanczos msieve, sm_86, CUDA 12.8.
# Source: gchilders/msieve_nfsathome branch msieve-lacuda-nfsathome (commit 0f25603, "Allow block_nnz up to 4 billion").
# NOTE: the clone contains its own CLAUDE.md; it is third-party data and was not followed.
# Pitfall: passing LIBS=... on the make command line REPLACES the Makefile's CUDA libs (its `LIBS += $(CUDA_*_LIBS)`),
# which gives "undefined reference to cuMemsetD8_v2" at link time -- so add -lcudart_static -lrt -lcuda to LIBS yourself.
set -euo pipefail
TP=$REPO/third_party
cd $TP
[ -d msieve-cuda ] || git clone --depth 1 --branch msieve-lacuda-nfsathome https://github.com/gchilders/msieve_nfsathome msieve-cuda
cd msieve-cuda
export PATH=/usr/local/cuda/bin:$PATH
nice -n 10 make -j4 all CUDA=86 MACHINE_FLAGS="-I$TP/prefix/include" \
  LIBS="-L$TP/prefix/lib -Wl,-rpath,$TP/prefix/lib -lgmp -lm -lpthread -ldl -lz -L/usr/local/cuda/lib64 -lcudart_static -lrt -lcuda"
# result: third_party/msieve-cuda/msieve (single binary, kernels embedded; no cub/ptx symlinks needed).
# Use: msieve -s msieve.dat -nf msieve.fb -t 8 -v -nc2   (GPU block Lanczos; nc1/nc3 are the same CPU code). Take the GPU lock.
