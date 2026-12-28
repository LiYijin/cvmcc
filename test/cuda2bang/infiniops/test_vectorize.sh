#!/usr/bin/env bash
# Check that vectorization follows data flow rather than the kernel name.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ops=${1:-"$here/../../../../InfiniOps"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
kernel=native/cuda/ops/moe_sum/kernel.cuh
mkdir -p "$tmp/$(dirname "$kernel")"
export CPATH="$tmp:$here:$ops/src${CPATH:+:$CPATH}"
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_VECTORIZE_REDUCTIONS=1
sed 's/MoeSumKernel/MaskedSum/g' "$here/moe_sum.cu" > "$tmp/input.cu"
sed 's/MoeSumKernel/MaskedSum/g' "$ops/src/$kernel" > "$tmp/$kernel"
generate() {
  bash "$here/../gen_bang_code.sh" "$tmp/input.cu"
  test "$(grep -c '^__mlu_global__ void MaskedSum(' "$tmp/input.mlu")" = 6
}
generate
test "$(grep -c __bang_add "$tmp/input.mlu")" = 6
# A column-dependent slot predicate cannot be shared by a tile.
sed -i 's/expert_id < 0/expert_id < hidden/' "$tmp/$kernel"
generate
test "$(grep -c __bang_add "$tmp/input.mlu")" = 0
