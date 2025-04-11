__global__ void batchnorm2d_v5(float* in, float* out, float* weight, float* bias, int batch_size, int channel_num, int image_size, int offset)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
    int channel_idx = idx / image_size % channel_num;
    out[idx] = in[idx] * weight[channel_idx] + bias[channel_idx];
}