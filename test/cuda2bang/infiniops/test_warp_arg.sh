#!/usr/bin/env bash
# Check both directions of a score/key reduction and the unordered fallback.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CUDA'
__global__ void ArgMax(int *out, const float *scores, int n) {
  int i = threadIdx.x, key = i;
  float value = scores[i];
  for (int d = n / 2; d > 0; d /= 2) {
    float v = __shfl_xor_sync(0xffffffff, value, d, 32);
    int k = __shfl_xor_sync(0xffffffff, key, d, 32);
    if (v > value || (v == value && k < key)) {
      value = v;
      key = k;
    }
  }
  out[i] = key;
}
__global__ void ArgMin(int *out, const float *scores, int n) {
  int i = threadIdx.x, key = i;
  float value = scores[i];
  for (int d = n / 2; d > 0; d /= 2) {
    float v = __shfl_xor_sync(0xffffffff, value, d, 32);
    int k = __shfl_xor_sync(0xffffffff, key, d, 32);
    if (value > v || (v == value && k > key)) {
      value = v;
      key = k;
    }
  }
  out[i] = key;
}
CUDA
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=32 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_COOPERATIVE_WIDTH=32
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/probe.cu"
test "$(grep -c 'ordered XOR arg reduction' "$tmp/out.mlu")" = 2
# An observable score can carry a lane-specific sign of zero even when
# both keys compare equal. That case must retain the complete butterfly.
sed -e 's/int \*out, const float/float *selected, int *out, const float/' \
    -e 's/out\[i\] = key;/out[i] = key; selected[i] = value;/' \
    "$tmp/probe.cu" > "$tmp/visible.cu"
bash "$here/../gen_bang_code.sh" -o "$tmp/visible.mlu" "$tmp/visible.cu"
if grep -q 'ordered XOR arg reduction' "$tmp/visible.mlu"; then exit 1; fi
cat >> "$tmp/out.mlu" <<'HOST'
#include <cnrt.h>
extern "C" int run(int *out, float *src, int n, cnrtQueue_t stream) {
  cnrtDim3_t dim{1, 1, 1};
  ArgMax_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out, src, n);
  ArgMin_lanes32<<<dim, cnrtFuncTypeBlock, stream>>>(out+32, src, n);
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
run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
stream = torch.mlu.current_stream().mlu_stream
lanes = torch.arange(32)
out = torch.empty((2, 32), dtype=torch.int32, device="mlu")
for n in (32, 16, 2, 1):
    for values in ([3., 1., 3., 1.], [0., -0.], [float("inf"), -float("inf")],
                   [float("nan"), 4., -3., 2.]):
        v = torch.tensor(values * (32 // len(values)))
        src = v.to("mlu")
        assert run(out.data_ptr(), src.data_ptr(), n, stream) == 0
        for j, direction in enumerate((1, -1)):
            a, key, d = v, lanes, n // 2
            while d:
                peer = lanes ^ d
                b, k = a[peer], key[peer]
                take = (b * direction > a * direction) | (
                    (b == a) & (k * direction < key * direction)
                )
                a, key = torch.where(take, b, a), torch.where(take, k, key)
                d //= 2
            assert torch.equal(out[j].cpu(), key)
print("XOR score/key reductions passed")
PY
fi
