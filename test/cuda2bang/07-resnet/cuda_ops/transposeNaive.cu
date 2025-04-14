__global__ void transposeNaive(float *A, float *B, int M, int N, int offset)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
  int x = idx / M;
  int y = idx % M;
  
  if (y < M && x < N) {
    B[x * M + y] = A[y * N + x];
  }
}