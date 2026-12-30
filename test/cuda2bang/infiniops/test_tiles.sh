#!/usr/bin/env bash
# Compile real instantiation units and check that the optimized and scalar
# translations both remain valid BANG programs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ops=${1:-"$here/../../../../InfiniOps"}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CPATH="$ops/cmake/cuda2bang:$ops/src"
export POLYGEIST_VECTORIZE_SIZE=1
convert() {
    local name=$1
    if [[ $name != fixture ]]; then
        python3 "$ops/cmake/cuda2bang/prepare.py" "$ops/src" \
            "$ops/src/native/cambricon/ops/$name/cuda2bang.cu" "$tmp/input.cu"
    fi
    export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=$2
    bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/input.cu"
    if [[ $name == matmul || $name == layer_norm || $name == pad || $name == sum || $name == quick_gelu || $name == i8_gemm ]]; then
        sed -i "1i#include \"native/cambricon/ops/$name/layout.h\"" "$tmp/out.mlu"
    fi
    cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 \
        -c "$tmp/out.mlu" -o "$tmp/out.o"
}
export CUDA2BANG_VECTORIZE_FLOAT=1
convert fused_qk_norm 1
grep -q '__bang_mul_scalar' "$tmp/out.mlu"
grep -q '__bang_sum' "$tmp/out.mlu"
convert causal_softmax 1
grep -q '__bang_argmax(' "$tmp/out.mlu"
grep -q '__cn_vector_exp_f32' "$tmp/out.mlu"
export CUDA2BANG_BATCH_BUFFERS=3
convert swiglu 1024
test "$(grep -c 'taskIdY \* batch_stride_' "$tmp/out.mlu")" = 9
unset CUDA2BANG_BATCH_BUFFERS
test "$(grep -c __cn_vector_rcp_f32_rn "$tmp/out.mlu")" = 3
grep -q "while (true)" "$tmp/out.mlu"
# Exercise the vector map independently of the layout-aware CUDA kernel.
cat > "$tmp/input.cu" <<'CUDA'
#include <stdint.h>
template <typename T>
__global__ void Logistic(T* out, const T* input, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    float x = (float)input[i];
    float y = __frcp_rn(__fadd_rn(1.0f, __expf(-x)));
    out[i] = (T)__fmul_rn(y, x);
  }
}
template __global__ void Logistic<float>(float*, const float*, size_t);
template __global__ void Logistic<__fp16>(__fp16*, const __fp16*, size_t);
template __global__ void Logistic<__bf16>(__bf16*, const __bf16*, size_t);
CUDA
convert fixture 1
test "$(grep -c '__cn_vector_rcp_f32_rn(' "$tmp/out.mlu")" = 3
export CUDA2BANG_VECTORIZE_FLOAT=0
convert fixture 1
if grep -q '__cn_vector_rcp_f32_rn(' "$tmp/out.mlu"; then exit 1; fi
convert causal_softmax 1
if grep -q '__cn_vector_exp_f32' "$tmp/out.mlu"; then exit 1; fi
convert get_cutlass_moe_mm_data 1
test "$(grep -c __bang_atomic_add "$tmp/out.mlu")" = 2
export CUDA2BANG_TILE_THREADS=1
convert clover_mask_routes 64
grep -q 'GDRAM2NRAM' "$tmp/out.mlu"
grep -q 'NRAM2GDRAM' "$tmp/out.mlu"
convert take 1
grep -Fq 'printf("Take index out of range\n")' "$tmp/out.mlu"
export CUDA2BANG_BOOL_SUFFIX=1
convert rotary_embedding_infinilm 1
for variant in true false; do
    test "$(grep -c "void RopeKernel_${variant}(" "$tmp/out.mlu")" = 18
done
unset CUDA2BANG_BOOL_SUFFIX
export CUDA2BANG_VECTORIZE_FLOAT=1
# The layout type belongs to the launcher. Include it for standalone cncc.
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1024
cp "$ops/src/native/cambricon/ops/cast/cuda2bang.cu" "$tmp/input.cu"
cat >> "$tmp/input.cu" <<'CUDA'
template <typename In, typename Out>
__global__ void Convert(const In* src, Out* dst, int64_t count) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = (Out)src[i];
}
template __global__ void Convert(const float*, __fp16*, int64_t);
template __global__ void Convert(const float*, __bf16*, int64_t);
template __global__ void Convert(const __fp16*, float*, int64_t);
template __global__ void Convert(const __bf16*, float*, int64_t);
CUDA
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/input.cu"
for conversion in half2float float2half bfloat162float float2bfloat16; do
    grep -q "__bang_${conversion}(" "$tmp/out.mlu"
done
cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 \
    -include "$ops/src/native/cambricon/ops/cast/layout.h" \
    -c "$tmp/out.mlu" -o "$tmp/out.o"
test "$(grep -c "size_t start =" "$tmp/out.mlu")" = 9

# Lane-dependent choices must not become block-wide predicates.
unset CUDA2BANG_TILE_THREADS
cat > "$tmp/input.cu" <<'CUDA'
__global__ void Mixed(float* dst, const float* src, size_t n, const bool* flags) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[flags[i] ? i : n - 1 - i];
}
CUDA
convert fixture 1024
if grep -q 'GDRAM2NRAM' "$tmp/out.mlu"; then exit 1; fi
export CUDA2BANG_VECTORIZE_FLOAT=0
convert swiglu 1024
if grep -q '__cn_vector_rcp_f32_rn' "$tmp/out.mlu"; then exit 1; fi

# Only the adjacent ranges form a split copy. A reversed second range
# requires the original scalar loop.
export CUDA2BANG_TILE_THREADS=1 CUDA2BANG_BATCH_BUFFERS=3
export CUDA2BANG_BATCH_Z=1
export CUDA2BANG_SPLIT_PAIR=1
convert cat 1
unset CUDA2BANG_SPLIT_PAIR
grep -q "alt_a && taskIdZ == 1" "$tmp/out.mlu"
unset CUDA2BANG_BATCH_Z
grep -q 'taskIdZ \* plane_stride_2' "$tmp/out.mlu"
test "$(grep -c GDRAM2NRAM "$tmp/out.mlu")" = 2
test "$(grep -c NRAM2GDRAM "$tmp/out.mlu")" = 2
grep -q 'taskIdY \* batch_stride_2' "$tmp/out.mlu"
cat > "$tmp/input.cu" <<'CUDA'
__global__ void ReverseTail(const char* a, const char* b, char* dst,
                            size_t cut, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = i < cut ? a[i] : b[n - 1 - i];
}
CUDA
convert fixture 1
if grep -q 'GDRAM2NRAM' "$tmp/out.mlu"; then exit 1; fi

# Affine maps support interleaved stores and a batch ABI with scalar
# arguments interspersed between the data pointers.
unset CUDA2BANG_TILE_THREADS
export CUDA2BANG_VECTORIZE_FLOAT=1 CUDA2BANG_VECTORIZE_AFFINE=1
export CUDA2BANG_BATCH_BUFFERS=2
convert linear 1
test "$(grep -c '__bang_sum(' "$tmp/out.mlu")" = 3
test "$(grep -c 'taskIdY \* batch_stride_1' "$tmp/out.mlu")" = 3
unset CUDA2BANG_BATCH_BUFFERS
convert layer_norm 1
# Both optional-input paths use vector scaling and dynamic output DMA.
test "$(grep -c __bang_mul_scalar "$tmp/out.mlu")" = 6
test "$(grep -c NRAM2GDRAM "$tmp/out.mlu")" = 12
test "$(grep -c '__bang_sum(' "$tmp/out.mlu")" = 6
convert matmul 1
test "$(grep -c '__bang_sum(' "$tmp/out.mlu")" = 3
export CUDA2BANG_BOOL_SUFFIX=1
convert rotary_embedding_infinilm 1
test "$(grep -c '__bang_mul(' "$tmp/out.mlu")" = 144
test "$(grep -c 'NRAM2GDRAM, 2 \* sizeof' "$tmp/out.mlu")" = 36
unset CUDA2BANG_BOOL_SUFFIX
convert paged_attention_infinilm 1
grep -q '__bang_sum(' "$tmp/out.mlu"
grep -q 'NRAM2NRAM' "$tmp/out.mlu"
# An indirect store is not an independent constant-stride map.
cat > "$tmp/input.cu" <<'CUDA'
__global__ void Scatter(float* dst, const float* src, const int* keys, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[keys[i]] = src[i] * src[i];
}
CUDA
convert fixture 1
if grep -q '__bang_mul(' "$tmp/out.mlu"; then exit 1; fi

# The local-memory sweep returns four floats by value per lane. The
# compiler can forward all four fields without staging the record twice.
unset CUDA2BANG_VECTORIZE_AFFINE CUDA2BANG_BOOL_SUFFIX
export CUDA2BANG_VECTORIZE_FLOAT=0 CUDA2BANG_COOPERATIVE_WIDTH=32
convert clover_local_memory 512
grep -q "#pragma unroll" "$tmp/out.mlu"
grep -q 'CloverLocalMemoryKernel_lanes32' "$tmp/out.mlu"
if grep -Eq 'CvmccStorage<16, 4> v[0-9]+ =' "$tmp/out.mlu"; then exit 1; fi

# A grid-stride row is read once per phase. Quantization still uses
# the scalar rounding expression and the CUDA reduction tree.
unset CUDA2BANG_COOPERATIVE_WIDTH
export CUDA2BANG_STAGE_ROWS=1
convert per_channel_quant_i8 256
test "$(grep -c GDRAM2NRAM "$tmp/out.mlu")" = 6
test "$(grep -c NRAM2GDRAM "$tmp/out.mlu")" = 3
test "$(grep -c 'while (true)' "$tmp/out.mlu")" = 3
# Uniform step bookkeeping no longer runs a 256-lane loop.
if grep -A1 'while (true)' "$tmp/out.mlu" | grep -q 'for (size_t'; then exit 1; fi
cat > "$tmp/input.cu" <<'CUDA'
__global__ void Strided(const float *src, float *dst, size_t n) {
  for (size_t i = threadIdx.x; i < n; i += blockDim.x)
    dst[2*i] = src[i];
}
CUDA
convert fixture 256
if grep -q 'tileBase' "$tmp/out.mlu"; then exit 1; fi

# Rectangular copies retain the original scalar loop for strided layouts.
export CUDA2BANG_VECTORIZE_STRIPES=1
convert per_channel_quant_i8 256
test "$(grep -c '__bang_abs(' "$tmp/out.mlu")" = 3
test "$(grep -c '__bang_float2int8_tz(' "$tmp/out.mlu")" = 3
test "$(grep -c ' <= 4096' "$tmp/out.mlu")" = 6
# A different rounding bias must keep the original scalar conversion.
sed -i 's/0.5f/0.25f/g' "$tmp/input.cu"
convert fixture 256
if grep -q '__bang_float2int8_tz' "$tmp/out.mlu"; then exit 1; fi
unset CUDA2BANG_STAGE_ROWS CUDA2BANG_VECTORIZE_STRIPES

export CUDA2BANG_COLUMN_GRID=1 CUDA2BANG_BATCH_BUFFERS=2 CUDA2BANG_INDEX_DIV=1
convert sum 1
test "$(grep -c '__bang_add(acc, acc, part' "$tmp/out.mlu")" = 3
test "$(grep -c 'colStep == 1' "$tmp/out.mlu")" = 3
test "$(grep -c '0xffffffffULL' "$tmp/out.mlu")" = 3
unset CUDA2BANG_COLUMN_GRID CUDA2BANG_BATCH_BUFFERS CUDA2BANG_INDEX_DIV
export CUDA2BANG_INDEX_DIV=1 CUDA2BANG_RECT_COPY=1
convert pad 1
test "$(grep -c GDRAM2NRAM "$tmp/out.mlu")" = 3
test "$(grep -c NRAM2GDRAM "$tmp/out.mlu")" = 3
test "$(grep -c 'while (true)' "$tmp/out.mlu")" = 3
unset CUDA2BANG_RECT_COPY
convert pad 1
if grep -q GDRAM2NRAM "$tmp/out.mlu"; then exit 1; fi

# Logical grids and NRAM staging for independent scalar CUDA blocks.
unset CUDA2BANG_INDEX_DIV
export CUDA2BANG_GRID_ROWS=1
convert kv_caching_infinilm 1
test "$(grep -c 'const size_t rowBase' "$tmp/out.mlu")" = 6
grep -q 'dst\[k \*' "$tmp/out.mlu"
cat > "$tmp/input.cu" <<'CUDA'
__global__ void Permutation(float *dst, const float *src, size_t n, size_t cols) {
  for (size_t i = blockIdx.x; i < n; i += gridDim.x)
    dst[i] = src[(i / cols) * cols + (i % cols ^ 1)];
}
CUDA
convert fixture 1
if grep -q rowBase "$tmp/out.mlu"; then exit 1; fi
unset CUDA2BANG_GRID_ROWS

export CUDA2BANG_CACHE_INPUTS=0:3
convert take 1
grep -q cache_v1 "$tmp/out.mlu"
unset CUDA2BANG_CACHE_INPUTS

export CUDA2BANG_CACHE_ROWS=0:4:8,1:5:8,2:3:7
convert topksoftmax_infinilm 1
test "$(grep -c 'NRAM2GDRAM' "$tmp/out.mlu")" = 6
test "$(grep -c 'GDRAM2NRAM' "$tmp/out.mlu")" = 3
if grep -q 'seen\[' "$tmp/out.mlu"; then exit 1; fi
export CUDA2BANG_CACHE_SELECTION=1
convert topksoftmax_infinilm 1
test "$(grep -c '__bang_findfirst1(matches, padded)' "$tmp/out.mlu")" = 3
test "$(grep -c '__bang_argmax(peak, scores, padded)' "$tmp/out.mlu")" = 3
unset CUDA2BANG_CACHE_ROWS CUDA2BANG_CACHE_SELECTION

export CUDA2BANG_TILE_THREADS=1
convert clover_live_mask 64
test "$(grep -c '__bang_eq_scalar(' "$tmp/out.mlu")" = 4
test "$(grep -c '__bang_bor(' "$tmp/out.mlu")" = 2
unset CUDA2BANG_TILE_THREADS

export CUDA2BANG_INDEX_DIV=1 CUDA2BANG_STAGE_MAP=1
convert quick_gelu 1
test "$(grep -c 'size_t span' "$tmp/out.mlu")" = 3
test "$(grep -c 'tile\[lane\] =' "$tmp/out.mlu")" = 3
convert i8_gemm 1
test "$(grep -c "__bang_mul_scalar(tmp, scales" "$tmp/out.mlu")" = 3
test "$(grep -c "while (true)" "$tmp/out.mlu")" = 3
unset CUDA2BANG_STAGE_MAP CUDA2BANG_INDEX_DIV

export CUDA2BANG_VECTORIZE_FLOAT=1 CUDA2BANG_VECTORIZE_AFFINE=1
export CUDA2BANG_BOOL_SUFFIX=1 CUDA2BANG_FUSE_Y=1 CUDA2BANG_PERSISTENT_X=1
convert rotary_embedding_infinilm 1
test "$(grep -c 'count \*= rowsY' "$tmp/out.mlu")" = 36
test "$(grep -c 'logicalX += taskDimX' "$tmp/out.mlu")" = 36
export CUDA2BANG_VECTORIZE_FLOAT=0
convert rotary_embedding_infinilm 1
test "$(grep -c 'auto runBlock' "$tmp/out.mlu")" = 36
unset CUDA2BANG_BOOL_SUFFIX CUDA2BANG_FUSE_Y CUDA2BANG_PERSISTENT_X

export CUDA2BANG_VECTORIZE_FLOAT=1 CUDA2BANG_BATCH_BUFFERS=2 CUDA2BANG_DOT_GROUP=X
convert linear 1
test "$(grep -c '__bang_cycle_mul' "$tmp/out.mlu")" = 3
export CUDA2BANG_BATCH_BUFFERS=3 CUDA2BANG_DOT_GROUP=Y CUDA2BANG_BATCH_Z=1
convert matmul 1
test "$(grep -c '__bang_transpose' "$tmp/out.mlu")" = 3
test "$(grep -c 'dotResults\[lane\]' "$tmp/out.mlu")" = 3
export CUDA2BANG_VECTORIZE_FLOAT=0
convert matmul 1
if grep -q 'dotResults' "$tmp/out.mlu"; then exit 1; fi
