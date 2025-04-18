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

__global__ void layernorm(float *out, const float *gamma,
                          const float *beta) {
  int tid = threadIdx.x;
  __shared__ float s_mean;
  __shared__ float s_variance;
  float mean = 0.0f;
  float variance = 0.0f;

  float *out_ptr = (float *)out;
  const float *gamma_ptr = (float *)gamma;
  const float *beta_ptr = (float *)beta;

  float local_out = 0.0f;
  int id = blockIdx.x * kHiddenDim + tid;
  float local_out_fp = (out_ptr[id]);
  local_out = local_out + local_out_fp;

  mean = blockReduceSum(local_out);
  if (threadIdx.x == 0)
    s_mean = mean / kHiddenDim;
  __syncthreads();

  variance = (local_out_fp - s_mean) * (local_out_fp - s_mean);
  variance = blockReduceSum(variance);
  if (threadIdx.x == 0)
    s_variance = 1.0f / sqrtf(variance / kHiddenDim + 1e-6f);
  __syncthreads();

  float gamma_val = ((gamma_ptr[tid]));
  float beta_val = ((beta_ptr[tid]));
  local_out_fp = (local_out_fp - s_mean) * s_variance * gamma_val + beta_val;
  float temp = (local_out_fp);
  out_ptr[id] = temp;
}

