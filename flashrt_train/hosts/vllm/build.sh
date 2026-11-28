#!/bin/bash
# Builds the paged attention kernel's shared library for the engine hook (frt_paged_attn.py) and the kernel's test,
# with nvcc directly: the hook needs the kernel and its C entry only, not the training engine.
#   [ARCH=sm_80] [OUT=<this directory>] [NVCC=nvcc] bash build.sh
# The library takes the CUDA runtime the process already has (torch's): its launches go to torch's streams and into
# captured graphs. nvcc links the runtime statically by default, hence -cudart shared.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-$HERE}
NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-sm_80}
mkdir -p "$OUT"
"$NVCC" -O3 -std=c++17 -arch=$ARCH -I "$ROOT/native" "$ROOT/native/kernels/paged_attention.cu" "$ROOT/tests/native/kernels/test_paged_attention.cpp" -o "$OUT/test_paged_attention"
"$NVCC" -O3 -std=c++17 -arch=$ARCH -cudart shared -shared -Xcompiler -fPIC -I "$ROOT/native" "$ROOT/native/kernels/paged_attention.cu" "$HERE/paged_attention_capi.cpp" -o "$OUT/libfrt_paged_attention.so"
ls -la "$OUT/test_paged_attention" "$OUT/libfrt_paged_attention.so"
