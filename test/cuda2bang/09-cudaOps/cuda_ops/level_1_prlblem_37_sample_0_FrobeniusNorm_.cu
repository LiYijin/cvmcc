#include <cuda_runtime.h>
#include <cuda.h>

__global__ void square_sum_kernel(const float* input, float* output, int size) {
    float norm = 0.0f;
    for (int i = 0; i < size; ++i) {
        float val = input[i];
        norm += val * val;
    }
    norm = sqrtf(norm);

    output[0] = norm;
}

__global__ void frobenius_norm_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && idx != 0) {
        float norm_val = output[0]; 
        output[idx] = input[idx] / norm_val;
    }
}

