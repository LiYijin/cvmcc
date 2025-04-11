#include "cuda_op.h"

__global__ void layernorm(float *out, const float *gamma,
                          const float *beta, int blockLoopIter)
{
    int tid = threadIdx.x;
    __shared__ float s_mean;
    __shared__ float s_variance;
    float mean = 0.0f;
    float variance = 0.0f;

    float *out_ptr = (float*) out;
    const float *gamma_ptr = (float*)gamma;
    const float *beta_ptr = (float*)beta;

    float local_out = 0.0f;
    // int block_id = block_iter * gridDim.x + blockIdx.x;
    // int block_id = blockIdx.x * 12 + block_iter;
    int block_id = blockIdx.x * 12 + blockLoopIter;
    int id = block_id * kHiddenDim + tid;
    float local_out_fp = (out_ptr[id]);
    local_out = local_out + local_out_fp;

    // mean = blockReduceSum(local_out);

    static __shared__ float shared[32];
    int lane = threadIdx.x & 0x1f;
    int wid = threadIdx.x >> 5;

    // local_out = warpReduceSum(local_out);
    static __shared__ float sharedWarpUse[768];
    sharedWarpUse[threadIdx.x] = local_out;
    __syncthreads();

    for(unsigned int s = 16; s > 0; s >>= 1) {
      if(lane < s) {
        sharedWarpUse[threadIdx.x] = sharedWarpUse[threadIdx.x] + sharedWarpUse[threadIdx.x + s];
      }
      __syncthreads();
    }

    if (lane == 0)
      shared[wid] = sharedWarpUse[threadIdx.x];
    
    __syncthreads();

    local_out = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    // local_out = warpReduceSum(local_out);

    sharedWarpUse[threadIdx.x] = local_out;
    __syncthreads();

    for(unsigned int s = 16; s > 0; s >>= 1) {
      if(lane < s) {
        sharedWarpUse[threadIdx.x] = sharedWarpUse[threadIdx.x] + sharedWarpUse[threadIdx.x + s];
      }
      __syncthreads();
    }

    mean = sharedWarpUse[0];

    __syncthreads();




    if (threadIdx.x == 0)
      s_mean = mean / kHiddenDim;
    __syncthreads();

    variance = (local_out_fp - s_mean) * (local_out_fp - s_mean);
    // variance = blockReduceSum(variance);



    // variance = warpReduceSum(variance);
    sharedWarpUse[threadIdx.x] = variance;
    __syncthreads();

    for(unsigned int s = 16; s > 0; s >>= 1) {
      if(lane < s) {
        sharedWarpUse[threadIdx.x] = sharedWarpUse[threadIdx.x] + sharedWarpUse[threadIdx.x + s];
      }
      __syncthreads();
    }

    if (lane == 0)
      shared[wid] = sharedWarpUse[threadIdx.x];
    
    __syncthreads();

    variance = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    // variance = warpReduceSum(variance);

    sharedWarpUse[threadIdx.x] = variance;
    __syncthreads();

    for(unsigned int s = 16; s > 0; s >>= 1) {
      if(lane < s) {
        sharedWarpUse[threadIdx.x] = sharedWarpUse[threadIdx.x] + sharedWarpUse[threadIdx.x + s];
      }
      __syncthreads();
    }

    variance = sharedWarpUse[0];


    if (threadIdx.x == 0)
    {
      s_variance = rsqrtf(variance / kHiddenDim + 1e-6f);
    }
      
    __syncthreads();

    float gamma_val = ((gamma_ptr[tid]));
    float beta_val = ((beta_ptr[tid]));
    local_out_fp =
        (local_out_fp - s_mean) * s_variance * gamma_val + beta_val;
    float temp = (local_out_fp);
    out_ptr[id] = temp;
}