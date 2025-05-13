#include <cuda_runtime.h>
#include <vector>

__global__ void rms_norm_kernel(const float* __restrict__ x, float* __restrict__ out,
    int batch_size, int num_features, int dim1, int dim2, float eps) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    int total_elements = batch_size * num_features * dim1 * dim2;
    if (idx >= total_elements)
    return;

    // Recover (b, c, i, j) from flat idx
    int j = idx % dim2;
    int temp1 = idx / dim2;
    int i = temp1 % dim1;
    int temp2 = temp1 / dim1;
    int c = temp2 % num_features;
    int b = temp2 / num_features;

    // Compute RMS over all c for fixed (b, i, j)
    // That is: for fixed (b, i, j), loop over c from 0 to num_features - 1
    // Each thread is responsible only for its own (b, c, i, j)
    float val = x[idx];

    // Use atomicAdd + two-pass strategy (one kernel would be inefficient here),
    // or compute locally per-thread and let each thread compute norm independently.

    // First, compute sum of squares for this (b, i, j) group
    // All threads redundantly do the same thing for their (b, i, j)
    float sum_sq = 0.0f;
    for (int cc = 0; cc < num_features; ++cc) {
    int idx2 = ((b * num_features + cc) * dim1 + i) * dim2 + j;
    float v = x[idx2];
    sum_sq += v * v;
    }

    float rms = sqrtf(sum_sq / num_features + eps);
    out[idx] = val / rms;
}
