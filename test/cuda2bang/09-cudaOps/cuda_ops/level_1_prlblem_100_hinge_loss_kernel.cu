__global__ void hinge_loss_unroll_kernel(const float* predictions, const float* targets, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        output[i] = fmaxf(0.0f, 1.0f - predictions[i] * targets[i]);
}