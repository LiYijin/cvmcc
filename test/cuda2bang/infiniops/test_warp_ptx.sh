#!/usr/bin/env bash
# Compile standalone patterns without naming or depending on an InfiniOps op.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/input.cu" <<'CUDA'
#include <stdint.h>
__global__ void UnsignedAlias(uint32_t* dst, uint32_t x, uint32_t bound) {
  dst[threadIdx.x] = (x >= bound) ? x >> 13 : 0;
}
__device__ __forceinline__ float Neighbor(float x) {
  __shared__ float shared[64];
  shared[threadIdx.x] = x;
  __syncthreads();
  return shared[threadIdx.x ^ 1];
}
__global__ void NestedShared(float* dst, const float* src, int rows) {
  for (int i = 0; i < rows; ++i) {
    int index = i * 64 + threadIdx.x;
    dst[index] = Neighbor(src[index]);
    __syncthreads();
  }
}
__global__ void Exchange(float* dst, const float* src, int active) {
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (warp < active) {
    for (int row = warp; row < 8; row += 2) {
      int i = 32 * row + lane;
      float x = __shfl_xor_sync(0xffffffff, src[i], 1);
      float y = __shfl_up_sync(0xffffffff, x, 1);
      float z = __shfl_down_sync(0xffffffff, x, 1);
      dst[i] = y + z + __shfl_sync(0xffffffff, x, 0);
    }
  }
}
__global__ void Packed(unsigned* dst, const uint16_t* src, unsigned a, unsigned b) {
  unsigned v, w;
  asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
               : "=r"(v) : "r"(a), "r"(b), "r"(a), "n"(234));
  asm volatile("prmt.b32 %0, %1, %2, %3;\n"
               : "=r"(w) : "r"(v), "n"(0x64646464), "n"(0x5250));
  dst[threadIdx.x] = (w >> 9) | src[threadIdx.x];
}
CUDA
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=64 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_COOPERATIVE_WIDTH=32
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/input.cu"
grep -Eq '\(uint32_t\).* >> ' "$tmp/out.mlu"
grep -Eq '\(uint32_t\).* >= \(uint32_t\)' "$tmp/out.mlu"
grep -q 'NestedShared_lanes32' "$tmp/out.mlu"
# A 64-float block array must not be cloned once per lane.
if grep -Fq '[16384]' "$tmp/out.mlu"; then exit 1; fi
grep -q 'Exchange_lanes32' "$tmp/out.mlu"
grep -q 'Packed_lanes32' "$tmp/out.mlu"
grep -q '(uint16_t)' "$tmp/out.mlu"
if grep -q '__nvvm_shfl' "$tmp/out.mlu"; then exit 1; fi
cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 \
    -c "$tmp/out.mlu" -o "$tmp/out.o"
