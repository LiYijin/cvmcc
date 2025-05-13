#include <cuda.h>
#include <cuda_runtime.h>

__global__ void tensor_matmul_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const int N, const int M, const int K, const int L) {
    
    // One thread computes one (n, m, l) output
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * M * L;

    if (idx >= total) return;

    // Recover (n, m, l) from flat idx
    int l = idx % L;
    int temp = idx / L;
    int m = temp % M;
    int n = temp / M;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a_val = A[n * M * K + m * K + k];   // A[n, m, k]
        float b_val = B[k * L + l];               // B[k, l]
        sum += a_val * b_val;
    }

    C[n * M * L + m * L + l] = sum; // C[n, m, l]
}

