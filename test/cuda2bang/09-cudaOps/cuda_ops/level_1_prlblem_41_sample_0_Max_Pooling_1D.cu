#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>

__global__ void maxpool1d_cuda_kernel(const float* __restrict__ input, float* __restrict__ output,
                                      int batch_size, int channels, int input_length, int output_length,
                                      int kernel_size, int stride, int padding, int dilation) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = batch_size * channels * output_length;
    if (tid >= total_threads) return;

    int out_idx = tid % output_length;
    int c = (tid / output_length) % channels;
    int b = tid / (channels * output_length);

    float max_val = -FLT_MAX;

    for (int k = 0; k < kernel_size; ++k) {
        int in_idx = out_idx * stride - padding + k * dilation;
        if (in_idx >= 0) {
            if (in_idx < input_length) {
                float val = input[(b * channels + c) * input_length + in_idx];
                if (val > max_val)
                    max_val = val;
            }
        }
    }

    output[tid] = max_val;
                                        
}
