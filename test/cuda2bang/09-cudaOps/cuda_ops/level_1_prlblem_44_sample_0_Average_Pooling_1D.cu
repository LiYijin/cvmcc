#include <cuda.h>
#include <cuda_runtime.h>

__global__ void avg_pool1d_kernel(
    float *input,
    float *output,
    int kernel_size,
    int stride,
    int padding,
    int input_length,
    int output_length,
    int batch_size,
    int in_channels) {

    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int channel = blockIdx.y;
    int batch = blockIdx.z;

    if (o >= output_length || channel >= in_channels || batch >= batch_size) return;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int pos_padded = o * stride + k;
        int pos_input = pos_padded - padding;
        
        if (pos_input >= 0 && pos_input < input_length) {
            int input_idx = batch * in_channels * input_length + channel * input_length + pos_input;
            sum += input[input_idx];
        }
    }

    output[batch * in_channels * output_length + channel * output_length + o] = sum / kernel_size;
}