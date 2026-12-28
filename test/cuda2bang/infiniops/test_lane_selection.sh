#!/usr/bin/env bash
# Check active prefixes and score/index tie breaking across two warps.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CUDA'
__global__ void BlockMax(int *out, const float *src) {
  __shared__ float values[64];
  __shared__ int ids[64];
  unsigned i = threadIdx.x;
  values[i] = src[i];
  ids[i] = i;
  __syncthreads();
  for (unsigned step = 32; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      float a = values[i], b = values[threadIdx.x + step];
      int x = ids[i], y = ids[threadIdx.x + step];
      if (b > a || (b == a && y < x)) {
        values[i] = b;
        ids[i] = y;
      }
    }
    __syncthreads();
  }
  if (i == 0) out[0] = ids[0];
}
__global__ void WarpMax(int *out, const float *src) {
  int i = threadIdx.x, x = i;
  float a = src[i];
  for (int d = 16; d; d >>= 1) {
    float b = __shfl_xor_sync(0xffffffff, a, d, 32);
    int y = __shfl_xor_sync(0xffffffff, x, d, 32);
    bool pick = b > a || (b == a && y < x);
    a = pick ? b : a;
    x = pick ? y : x;
  }
  out[i] = x;
}
CUDA
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=64 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_COOPERATIVE_WIDTH=32
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/probe.cu"
# Each reduction stage uses the shifted limit as its loop bound.
sed -n '/void BlockMax_/,/^}/p' "$tmp/out.mlu" | grep -Eq 'for .* < v[0-9]+;'
# Only the lane-zero condition write and the while exit remain.
test "$(sed -n '/void WarpMax_/,/^}/p' "$tmp/out.mlu" | grep -c 'if (')" = 2
cat >> "$tmp/out.mlu" <<'HOST'
#include <cnrt.h>
extern "C" int run(int* out, float* src, cnrtQueue_t stream) {
  cnrtDim3_t dim{1, 1, 1};
  WarpMax_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out, src);
  BlockMax_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+64, src);
  return cnrtGetLastError();
}
HOST
cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 -fPIC \
  -shared "$tmp/out.mlu" -lcnrt -o "$tmp/probe.so"
if [[ ${RUN_MLU:-0} == 1 ]]; then
python3 - "$tmp/probe.so" <<'PY'
import ctypes
import sys
import torch
import torch_mlu

run = ctypes.CDLL(sys.argv[1]).run
run.argtypes = [ctypes.c_void_p] * 3
for winners in ([0, 31, 33, 63], [31, 32], [63], range(64)):
    x = torch.full((64,), -5.0)
    x[list(winners)] = 1.0
    src = x.to("mlu")
    out = torch.empty(65, device="mlu", dtype=torch.int32)
    assert run(out.data_ptr(), src.data_ptr(), torch.mlu.current_stream().mlu_stream) == 0
    y = out.cpu()
    expected = x.view(2, 32).argmax(1) + torch.tensor([0, 32])
    assert torch.equal(y[:64], expected.repeat_interleave(32))
    assert y[64] == x.argmax()
print("Block and warp selection checks passed")
PY
fi
