#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>

__global__ void argmin_dim1_kernel(
    const float* __restrict__ input,
    int32_t* __restrict__ output,
    const int batch_size,
    const int dim1,
    const int dim2
    ) {
    int n = blockIdx.x; // batch index

    int k = threadIdx.x + blockIdx.y * blockDim.x; // dim2 index
    if (k >= dim2) return;

    // Initialize min value and index
    float min_val = FLT_MAX;
    int32_t min_idx = 0;

    for (int d = 0; d < dim1; d++) {
        int idx = n * dim1 * dim2 + d * dim2 + k;
        float val = input[idx];
        if (val < min_val) {
            min_val = val;
            min_idx = d;
        }
    }

    // Write the index of the minimum value to output
    output[n * dim2 + k] = min_idx;
}
