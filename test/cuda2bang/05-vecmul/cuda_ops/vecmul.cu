#include <cuda_runtime.h>

__global__ void vecmul(float* out, const float* in0, const float* in1) {
    int i = threadIdx.x;
    out[i] = in0[i] * in1[i];
}