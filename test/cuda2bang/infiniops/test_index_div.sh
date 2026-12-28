#!/usr/bin/env bash
# Validate paired quotient/remainder on both sides of the narrowing guard.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.cu" <<'CUDA'
__global__ void Decode(long long *out, long long x, long long y) {
  auto r = x % y;
  auto q = x / y;
  out[0] = r;
  out[1] = q;
}
__global__ void UnsignedDecode(unsigned long long *out, unsigned long long x,
                               unsigned long long y) {
  auto r = x % y;
  auto q = x / y;
  out[0] = r;
  out[1] = q;
}
CUDA
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_INDEX_DIV=1
bash "$here/../gen_bang_code.sh" -o "$tmp/out.mlu" "$tmp/probe.cu"
test "$(grep -c 0xffffffffULL "$tmp/out.mlu")" = 2
if grep -q ' % ' "$tmp/out.mlu"; then exit 1; fi
cat >> "$tmp/out.mlu" <<'HOST'
#include <cnrt.h>
extern "C" int run(int64_t* out, int64_t x, int64_t y, cnrtQueue_t stream) {
  cnrtDim3_t dim{1, 1, 1};
  Decode<<<dim, cnrtFuncTypeBlock, stream>>>(out, x, y);
  UnsignedDecode<<<dim, cnrtFuncTypeBlock, stream>>>(out + 2, x, y);
  return cnrtGetLastError();
}
HOST
cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -O3 -fPIC \
  -shared "$tmp/out.mlu" -lcnrt -o "$tmp/probe.so"
if [[ ${RUN_MLU:-0} == 1 ]]; then
python3 - "$tmp/probe.so" <<'PY'
import ctypes as c
import sys
import torch
import torch_mlu

run = c.CDLL(sys.argv[1]).run
run.argtypes = [c.c_void_p, c.c_int64, c.c_int64, c.c_void_p]
out = torch.empty(4, device="mlu", dtype=torch.int64)
for x in [0, 37, 2**32 - 1, 2**32, 2**56 + 9, -17, -2**63]:
    for y in [1, 3, 2**32 - 1, 2**32 + 7, -7]:
        assert run(out.data_ptr(), x, y, torch.mlu.current_stream().mlu_stream) == 0
        q = abs(x) // abs(y) * (-1 if (x < 0) != (y < 0) else 1)
        uq, ur = divmod(x % 2**64, y % 2**64)
        expected = [x - q * y, q, c.c_int64(ur).value, c.c_int64(uq).value]
        assert out.cpu().tolist() == expected, (x, y, out.cpu(), expected)
print("35 signed and unsigned quotient/remainder pairs passed")
PY
fi
