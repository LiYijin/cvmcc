#!/usr/bin/env bash
# Usage: test.sh [InfiniOps root] [generated header]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ops=${1:-"$here/../../../../InfiniOps"}
out=${2:-}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# gen_bang_code.sh writes the intermediate object next to its input.
cp "$here/moe_sum.cu" "$tmp/"
export CPATH="$here:$ops/src${CPATH:+:$CPATH}"
# One CUDA block per token. A single lane walks all hidden elements.
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=1 POLYGEIST_VECTORIZE_SIZE=1
export CUDA2BANG_VECTORIZE_REDUCTIONS=${CUDA2BANG_VECTORIZE_REDUCTIONS:-1}
bash "$here/../gen_bang_code.sh" -v -o "$tmp/kernel.mlu" "$tmp/moe_sum.cu" \
  >"$tmp/compiler.log" 2>&1 || { tail -30 "$tmp/compiler.log" >&2; exit 1; }
test "$(grep -c '^__mlu_global__ void MoeSumKernel(' "$tmp/kernel.mlu")" = 6
if [[ "$CUDA2BANG_VECTORIZE_REDUCTIONS" == 1 ]]; then
  test "$(grep -c __bang_add "$tmp/kernel.mlu")" = 6
fi
cncc --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_613}" -std=c++17 -Wall -Werror \
  -O3 -c "$tmp/kernel.mlu" -o "$tmp/kernel.o"
if [[ -n "$out" ]]; then
  cp "$tmp/kernel.mlu" "$out"
fi
