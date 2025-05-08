__global__ void add(float* out, float* in1, float* in2, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = in1[idx] + in2[idx];
}