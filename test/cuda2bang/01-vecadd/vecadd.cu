
__global__ void vecadd(float* out, const float* in0, const float* in1) {
    int i = threadIdx.x;
    out[i] = in0[i] + in1[i];
}