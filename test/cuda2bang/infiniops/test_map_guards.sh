#!/usr/bin/env bash
# Negative tests on temporary fixtures. Leave the InfiniOps sources untouched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ops=${1:-"$here/../../../../InfiniOps"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CPATH="$tmp:$ops/cmake/cuda2bang:$ops/src"
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1 POLYGEIST_VECTORIZE_SIZE=1
prepare() {
  python3 "$ops/cmake/cuda2bang/prepare.py" "$ops/src" \
    "$ops/src/native/cambricon/ops/$1/cuda2bang.cu" "$tmp/input.cu"
}
convert() {
  bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/input.cu"
}

# A different tie break still allows caching, but first-match is incorrect.
prepare topksoftmax_infinilm
file=native/cuda/ops/topksoftmax_infinilm/kernel.cuh
mkdir -p "$tmp/$(dirname "$file")"
sed 's/index < best_index/index > best_index/' "$ops/src/$file" >"$tmp/$file"
grep -q 'index > best_index' "$tmp/$file"
CUDA2BANG_CACHE_SELECTION=1 convert
test "$(grep -c '__nram__ int8_t seen' "$tmp/out.mlu")" = 3
if grep -q '__bang_findfirst1' "$tmp/out.mlu"; then exit 1; fi

# A disjunction with an inequality must retain the scalar expression.
prepare clover_live_mask
file=native/cuda/ops/clover_live_mask/kernel.cuh
mkdir -p "$tmp/$(dirname "$file")"
sed 's/prev == mask/prev != mask/' "$ops/src/$file" >"$tmp/$file"
grep -q 'prev != mask' "$tmp/$file"
POLYGEIST_GPU_KERNEL_BLOCK_SIZE=64 CUDA2BANG_TILE_THREADS=1 convert
test "$(grep -c 'for (size_t lane=' "$tmp/out.mlu")" = 2
if grep -q '__bang_bor' "$tmp/out.mlu"; then exit 1; fi

# A shifted coordinate is not the recognized one-axis projection.
prepare quick_gelu
sed -i 's/coordinate \* layout.input_strides/(coordinate + 1) * layout.input_strides/' "$tmp/input.cu"
grep -q '(coordinate + 1)' "$tmp/input.cu"
CUDA2BANG_INDEX_DIV=1 CUDA2BANG_STAGE_MAP=1 convert
if grep -q 'tile\[lane\]' "$tmp/out.mlu"; then exit 1; fi

# A changed arithmetic operation must not select the scale-and-add path.
prepare i8_gemm
file=native/cambricon/ops/i8_gemm/device.cuh
mkdir -p "$tmp/$(dirname "$file")"
cp "$ops/src/$(dirname "$file")/layout.h" "$tmp/$(dirname "$file")/"
sed 's/value + float(bias/value - float(bias/' "$ops/src/$file" >"$tmp/$file"
grep -q 'value - float(bias' "$tmp/$file"
CUDA2BANG_INDEX_DIV=1 CUDA2BANG_STAGE_MAP=1 convert
test "$(grep -c 'while (true)' "$tmp/out.mlu")" = 3
if grep -q '__bang_mul_scalar' "$tmp/out.mlu"; then exit 1; fi
