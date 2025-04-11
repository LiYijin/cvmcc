__global__ void relu(float * in, float * out, const int n)
{
    // x = max(0, x)
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos < n) {
        out[pos] = max(0.0f, in[pos]);
        // out[pos] = (in[pos] < 0) ? 0 : (in[pos]);
    }
}