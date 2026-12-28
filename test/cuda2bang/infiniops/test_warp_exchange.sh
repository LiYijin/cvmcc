#!/usr/bin/env bash
# Check both static elimination and lane-dependent fallback on two warps.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CUDA'
__global__ void Butterfly(float *out, const float *src) {
  int i = threadIdx.x;
  float x = src[i];
  for (int off = 16; off > 0; off >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, off, 32);
  out[i] = x;
}
// Starting at 8 only sums half of each warp. Never broadcast a full sum.
__global__ void Partial(float *out, const float *src) {
  int i = threadIdx.x;
  float x = src[i];
  for (int off = 8; off > 0; off >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, off, 32);
  out[i] = x;
}
__global__ void Scan(float *out, const float *src) {
  int i = threadIdx.x;
  float x = src[i];
  for (int off = 1; off < 32; off <<= 1) {
    float below = __shfl_up_sync(0xffffffff, x, off, 32);
    if ((i & 31) >= off) x += below;
  }
  out[i] = x;
}
__global__ void Broadcast(float *out, const float *src) {
  int i = threadIdx.x;
  float x = src[i];
  for (int j = 0; j < 32; ++j)
    out[i * 32 + j] = __shfl_sync(0xffffffff, x, j, 32);
}
__global__ void Varying(float *out, const float *src) {
  int i = threadIdx.x;
  float x = src[i];
  out[i] = __shfl_sync(0xffffffff, x, i + 1, 32);
}
__global__ void Pair(float *out, const float *src) {
  int i = threadIdx.x;
  float a = src[i], b = src[63 - i];
  for (int off = 16; off > 0; off >>= 1) {
    float lo = __shfl_down_sync(0xffffffff, a, off, 32);
    float hi = __shfl_down_sync(0xffffffff, b, off, 32);
    if ((i & 31) + off < 32) {
      a += lo;
      b += hi;
    }
  }
  out[i] = a - b;
}
CUDA
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=64 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_COOPERATIVE_WIDTH=32
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/probe.cu"
# No separate publish loops in the butterfly or the uniform broadcast.
test "$(sed -n '/void Butterfly_/,/^}/p' "$tmp/out.mlu" | grep -c 'for (size_t')" = 4
test "$(sed -n '/void Butterfly_/,/^}/p' "$tmp/out.mlu" | grep -c 'while' || true)" = 0
sed -n '/void Partial_/,/^}/p' "$tmp/out.mlu" | grep -q 'while'
test "$(sed -n '/void Scan_/,/^}/p' "$tmp/out.mlu" | grep -c 'while' || true)" = 0
test "$(sed -n '/void Broadcast_/,/^}/p' "$tmp/out.mlu" | grep -c 'for (size_t')" = 4
sed -n '/void Varying_/,/^}/p' "$tmp/out.mlu" | grep -q ' | '
cat >> "$tmp/out.mlu" <<'HOST'
#include <cnrt.h>
extern "C" int run(float* out, float* src, cnrtQueue_t stream) {
  cnrtDim3_t dim{1, 1, 1};
  Butterfly_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out, src);
  Scan_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+256+64*32, src);
  Partial_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+192+64*32, src);
  Varying_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+64, src);
  Pair_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+128, src);
  Broadcast_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+192, src);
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
for offset in [0, -31, 100]:
    x = torch.arange(64, dtype=torch.float32) + offset
    src = x.to("mlu")
    out = torch.empty(320 + 64 * 32, device="mlu")
    assert run(out.data_ptr(), src.data_ptr(), torch.mlu.current_stream().mlu_stream) == 0
    y = out.cpu()
    rows = x.view(2, 32)
    assert torch.equal(y[:64], rows.sum(1).repeat_interleave(32))
    assert torch.equal(y[64:128], rows.roll(-1, 1).flatten())
    expected = (x - x.flip(0)).view(2, 32).flip(1).cumsum(1).flip(1)
    assert torch.equal(y[128:192], expected.flatten())
    assert torch.equal(y[192:-128].view(64, 32), rows.repeat_interleave(32, 0))
    assert torch.equal(y[-128:-64], x.view(4, 16).sum(1).repeat_interleave(16))
    assert torch.equal(y[-64:], rows.cumsum(1).flatten())
# Use cancellation to distinguish the CUDA tree from a serial sum.
rows = torch.tensor([1e8, 1., -1e8, 3.] * 8).repeat(2, 1)
rows[1] *= -1
src = rows.flatten().to("mlu")
assert run(out.data_ptr(), src.data_ptr(), torch.mlu.current_stream().mlu_stream) == 0
y = out.cpu()
total = prefix = rows
for d in [16, 8, 4, 2, 1]:
    total = total + total[:, torch.arange(32) ^ d]
for d in [1, 2, 4, 8, 16]:
    prefix = torch.cat((prefix[:, :d], prefix[:, d:] + prefix[:, :-d]), dim=1)
assert torch.equal(y[:64], total.flatten())
assert torch.equal(y[-64:], prefix.flatten())
print("Two-warp exchange checks passed")
PY
fi
