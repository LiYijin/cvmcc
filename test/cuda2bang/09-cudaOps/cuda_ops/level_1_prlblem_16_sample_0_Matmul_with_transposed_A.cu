#include <cuda_runtime.h>

#define TILE_SIZE 16

__global__ void MatMul_6_Kernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, 
                             int M, int K, int N) {
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int tidy = threadIdx.x / TILE_SIZE, tidx = threadIdx.x % TILE_SIZE;
    int row = blockIdx.y * TILE_SIZE + tidy;
    int col = blockIdx.x * TILE_SIZE + tidx;

    float value = 0.0f;

    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        int tiled_col = t * TILE_SIZE + tidx;
        int tiled_row = t * TILE_SIZE + tidy;

        if (row < M && tiled_col < K)
            tile_A[tidy][tidx] = A[row * K + tiled_col];
        else
            tile_A[tidy][tidx] = 0.0f;

        if (tiled_row < K && col < N)
            tile_B[tidy][tidx] = B[tiled_row * N + col];
        else
            tile_B[tidy][tidx] = 0.0f;

        __syncthreads();

        for (int i = 0; i < TILE_SIZE; ++i)
            value += tile_A[tidy][i] * tile_B[i][tidx];

        __syncthreads();
    }

    if (row < M && col < N)
        C[row * N + col] = value;
}
