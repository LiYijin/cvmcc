__global__ void softmax_v4(float * in, float * out) {
    const int idx = threadIdx.x;
    float block_sum = 0.0f;
    block_sum += __expf(in[idx]);
    const int WarpSize = 32;
    int lane = threadIdx.x % WarpSize;
  
    __shared__ volatile float shared[1024];
  
    shared[threadIdx.x] = block_sum;
    __syncthreads();
  
    if(threadIdx.x == 0) {
      for(int i = 1000; i < 1024; i++) {
        shared[i] = 0.0f;
      }
    }
    __syncthreads();
  
    for(unsigned int s = WarpSize / 2; s > 0; s >>= 1) {
      if(lane < s) {
        shared[threadIdx.x] = shared[threadIdx.x] + shared[threadIdx.x + s];
      }
      __syncthreads();
    }
    
  
    if(lane == 0)
      block_sum = shared[threadIdx.x];
    __syncthreads();
  
    __shared__ float shared_sum;
    shared_sum = 0;
    __syncthreads();
    
    if (threadIdx.x % WarpSize == 0) {
        atomicAdd(&shared_sum, block_sum);
    }
    __syncthreads();
    out[idx] = __expf(in[idx]) / shared_sum;
  }