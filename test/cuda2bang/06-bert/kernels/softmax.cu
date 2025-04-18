#include "cuda_op.h"

#pragma lower_to(_Z14blockReduceSumf, "polygeist.block_reduce_sum")
extern __device__ float blockReduceSum(float);

#pragma lower_to(_Z14blockReduceMaxf, "polygeist.block_reduce_max")
extern __device__ float blockReduceMax(float);

__global__ void softmax(float *qk_buf_, const float *attr_mask,
                        const float scalar)
{
  const int seq_id = blockIdx.x % kSeqLength;
  const int head_id = blockIdx.x / kSeqLength;
  const int warp_cols_num = kSeqLength / kWarpSize;
  const int tid = threadIdx.x;
  const int qk_offset =
      (head_id * kSeqLength + seq_id) * kSeqLength + tid;
  const int mask_offset = (seq_id * kSeqLength) + tid;

  __shared__ volatile float qk[warp_cols_num * kWarpSize];
  float max_val = -1e20f;
  

  for (int i = 0; i < warp_cols_num; ++i)
  {
    float mask_val = attr_mask[mask_offset + i * kWarpSize];

    float temp = 1.0f - mask_val;
    float mask_val_tmp = temp * -10000.0f;
    
    qk[tid + i * kWarpSize] = qk_buf_[qk_offset + i * kWarpSize];
    qk[tid + i * kWarpSize] = scalar * qk[tid + i * kWarpSize] + mask_val_tmp;

    max_val = max(max_val, qk[tid + i * kWarpSize]);
  }

  // compute warpReduceMax(max_val)
  // The reson why here only need warpReduceMax is that the blockDim is 32, so warpReduceMax is enough.
#if 0
  __shared__ volatile float shared[1024];
  int lane = tid % kWarpSize;

  shared[tid] = max_val;
  __syncthreads();

  for(unsigned int s = 16; s > 0; s >>= 1) {
    if(lane < s) {
      shared[tid] = max(shared[tid], shared[tid + s]);
    }
    __syncthreads();
  }

  max_val = shared[tid - lane];
  __syncthreads();
#else
  __syncthreads();
  max_val = blockReduceMax(max_val);
#endif


  float sum_val = 0.0f;
  for (int i = 0; i < warp_cols_num; ++i)
  {
    float temp2 = qk[tid + i * kWarpSize] - max_val;
    qk[tid + i * kWarpSize] = exp(temp2);
    sum_val = sum_val + qk[tid + i * kWarpSize];
  }
  
#if 0
  // compute warpReduceSum(sum_val)
  shared[tid] = sum_val;
  __syncthreads();

  for(unsigned int s = 16; s > 0; s >>= 1) { 
    if(lane < s) {
      shared[tid] = shared[tid] + shared[tid + s];
    }
    __syncthreads();
  }
  sum_val = shared[tid - lane];
#else
  sum_val = blockReduceSum(sum_val);
#endif

  float mean_val;
  mean_val = 1.0f / (sum_val + 1e-6f);

  for (int i = 0; i < warp_cols_num; ++i)
  {
    float temp = qk[tid + i * kWarpSize] * mean_val;
    qk[tid + i * kWarpSize] = temp;
    qk_buf_[qk_offset + i * kWarpSize] = qk[tid + i * kWarpSize];
  }
}
