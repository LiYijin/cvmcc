#include "cuda_op.h"

__global__ void add_bias_large(float *input, const float *bias,
                               float *output)
{
  const int m = kBatchSize * kSeqLength;
  const int n = kHiddenDim * kHiddenSize;
  float *src_ptr = (float*)input;
  float *dst_ptr = (float*)output;
  const float *bias_ptr = (float*)bias;

  for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < m * n;
       id = id + blockDim.x * gridDim.x)
  {
    float temp = src_ptr[id] + bias_ptr[id % n];
    dst_ptr[id] = temp;
    // dst_ptr[id] = __hadd2(src_ptr[id], (&bias_ptr[id % n]));
  }
}
