#include <cuda_runtime.h>
#include "cuda_op.h"

#pragma lower_to(_ZL4geluf, "npu.gelu")
static __inline__ __device__ float gelu(float val)
{
  float temp = val * val;
  float val_pow3 = val * temp;

  float tmp = 0.5f * (1.0f + tanh(0.7978845608028654f * (val + 0.044715f * val_pow3)));

  return val * tmp;
}

__global__ void activate(float *out)
{
  const int m = kBatchSize * kSeqLength;
  const int n = kHiddenDim * kHiddenSize;
  float *out_ptr = (float *)out;

  for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < m * n;
       id = id + blockDim.x * gridDim.x) {
    float temp = gelu(out_ptr[id]);
    out_ptr[id] = temp;
  }
}
