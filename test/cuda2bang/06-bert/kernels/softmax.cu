#include "cuda_op.h"

static __inline__ __device__ float warpReduceSum(float val) {
  // 使用 volatile 关键字保证共享内存访问的正确性
  __shared__ volatile float shared[1024];
  int lane = threadIdx.x % warpSize;

  // 将每个线程的值写入共享内存
  shared[threadIdx.x] = val;

  // 执行逐步归约操作，依次在 16, 8, 4, 2, 1 个线程内进行
  for (unsigned s = warpSize/2; s > 0; s >>= 1) {
    if (lane < s)
      shared[threadIdx.x] += shared[threadIdx.x + s];
    __syncthreads();
  }

  // 返回 warp 内的总和
  return shared[threadIdx.x - lane];
}

#pragma lower_to(_ZL14blockReduceSumf, "polygeist.block_reduce_sum")
static __inline__ __device__ float blockReduceSum(float val) {
  static __shared__ float shared[32];
  int lane = threadIdx.x & 0x1f;
  int wid = threadIdx.x >> 5;

  val = warpReduceSum(val);

  if (lane == 0)
    shared[wid] = val;
  __syncthreads();

  val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
  val = warpReduceSum(val);
  return val;
}

static __inline__ __device__ float warpReduceMax(float val) {
  // 使用 volatile 关键字保证共享内存访问的正确性
  __shared__ volatile float shared[1024];
  int lane = threadIdx.x % warpSize;

  // 将每个线程的值写入共享内存
  shared[threadIdx.x] = val;

  // 执行逐步归约操作，依次在 16, 8, 4, 2, 1 个线程内进行
  for (unsigned s = warpSize/2; s > 0; s >>= 1) {
    if (lane < s)
      shared[threadIdx.x] = max(shared[threadIdx.x], shared[threadIdx.x + s]);
    __syncthreads();
  }

  // 返回 warp 内的总和
  return shared[threadIdx.x - lane];
}

#pragma lower_to(_ZL14blockReduceMaxf, "polygeist.block_reduce_max")
static __inline__ __device__ float blockReduceMax(float val) {
  static __shared__ float shared[32];
  int lane = threadIdx.x & 0x1f;
  int wid = threadIdx.x >> 5;

  val = warpReduceMax(val);

  if (lane == 0)
    shared[wid] = val;
  __syncthreads();

  val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : -1e20f;
  val = warpReduceMax(val);
  return val;
}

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

  __syncthreads();

  // compute warpReduceMax(max_val)
  max_val = blockReduceMax(max_val);

  float sum_val = 0.0f;
  for (int i = 0; i < warp_cols_num; ++i)
  {
    float temp2 = qk[tid + i * kWarpSize] - max_val;
    qk[tid + i * kWarpSize] = exp(temp2);
    sum_val = sum_val + qk[tid + i * kWarpSize];
  }
  
  // compute warpReduceSum(sum_val)
  sum_val = blockReduceSum(sum_val);

  float mean_val;
  mean_val = 1.0f / (sum_val + 1e-6f);

  for (int i = 0; i < warp_cols_num; ++i)
  {
    float temp = qk[tid + i * kWarpSize] * mean_val;
    qk[tid + i * kWarpSize] = temp;
    qk_buf_[qk_offset + i * kWarpSize] = qk[tid + i * kWarpSize];
  }
}
