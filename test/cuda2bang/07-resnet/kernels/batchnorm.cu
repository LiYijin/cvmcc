__global__ void batchnorm(float* out, float* in, float* weight, float* bias, int channel_num, int image_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int channel_idx = idx / image_size % channel_num;
    out[idx] = in[idx] * weight[channel_idx] + bias[channel_idx];
}