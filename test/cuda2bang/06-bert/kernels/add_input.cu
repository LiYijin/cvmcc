__global__ void add_input(float *output, const float *input)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  
  const float *src_ptr = (float*)input;
  float *dst_ptr = (float*)output;
  float temp = src_ptr[tid] + dst_ptr[tid];
  dst_ptr[tid]  = temp;
  // // dst_ptr[tid] = __hadd2(src_ptr[tid], dst_ptr[tid]);
}
