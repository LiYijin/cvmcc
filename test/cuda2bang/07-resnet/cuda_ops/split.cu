__global__ void split(float * in, float * out1, float * out2, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out1[idx] = in[idx];
        out2[idx] = in[idx];
    }
}