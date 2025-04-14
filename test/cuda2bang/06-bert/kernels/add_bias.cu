__global__ void add_bias(float *input, const float *bias,
                         float *output)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int bias_id = threadIdx.x;
  
  float *src_ptr = (float*)input;
  float *dst_ptr = (float*)output;
  const float *bias_ptr = (float*)bias;
  float temp = src_ptr[tid] + bias_ptr[bias_id];
  dst_ptr[tid] = temp;
  // // dst_ptr[tid] = __hadd2(src_ptr[tid], (&bias_ptr[bias_id]));
}
