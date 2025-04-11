__global__ void paddingNaive(float *A, float *B ,int H, int W, int P)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int x = idx % (W + 2 * P);
  int y = idx / (W + 2 * P);
  if (y < H + 2 * P && x < W + 2 * P) {
    if (y >= P && y < H + P && x >= P && x < W + P) {
        B[(y) * (W + 2 * P) + x] = A[(y - P) * W + x - P];
    } else {
        B[y * (W + 2 * P) + x] = 0;
    }
  }
}