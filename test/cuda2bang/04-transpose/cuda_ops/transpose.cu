#include <cuda_runtime.h>

__global__ void transpose(float* out, const float* in) {
    int i = threadIdx.x;
    for (int j = 0; j < 128; j++) {
        out[i * 128 + j] = in[i + j * 128];
    }
}