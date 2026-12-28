// Instantiate the original template so Polygeist sees each device function.
#include "native/cuda/ops/moe_sum/kernel.cuh"

namespace infini::ops {
#define INSTANTIATE(Data, Index)                                               \
  template __global__ void MoeSumKernel<Device::Type::kNvidia, Data, Index>(    \
      const Data *, const Index *, const int32_t *, Data *, int64_t, int64_t,  \
      int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)

INSTANTIATE(float, int32_t);
INSTANTIATE(float, int64_t);
INSTANTIATE(__fp16, int32_t);
INSTANTIATE(__fp16, int64_t);
INSTANTIATE(__bf16, int32_t);
INSTANTIATE(__bf16, int64_t);
#undef INSTANTIATE
} // namespace infini::ops
