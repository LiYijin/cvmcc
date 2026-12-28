#!/usr/bin/env bash
# Exercise real CUDA specializations, with all output confined to a build tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ops=${1:-"$here/../../../../InfiniOps"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CPATH="$ops/cmake/cuda2bang:$ops/src"
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1 POLYGEIST_VECTORIZE_SIZE=1
convert() {
    cp "$ops/src/native/cambricon/ops/$1/cuda2bang.cu" "$tmp/input.cu"
    bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/input.cu"
    cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 \
        -c "$tmp/out.mlu" -o "$tmp/out.o"
}
CUDA2BANG_SHARED_BYTES=4096 convert moe_align_block_size
grep -Eq '__nram__ .*\[4096\]' "$tmp/out.mlu"
if grep -q '__bang_atomic_add' "$tmp/out.mlu"; then exit 1; fi
CUDA2BANG_BOOL_SUFFIX=1 convert reshape_and_cache
for suffix in false_false true_false true_true; do
    test "$(grep -c "__mlu_global__ void ReshapeAndCacheKernel_$suffix(" "$tmp/out.mlu")" = 3
done
grep -q '__builtin_bit_cast(uint32_t' "$tmp/out.mlu"
