__global__ void layer_norm_kernel(
    const float* x,
    const float* mean,
    const float* var,
    const float* gamma,
    const float* beta,
    float* y,
    int N, int C, int H, int W, int groups,
    float epsilon
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (index >= total_elements) return;

    int n = index / (C * H * W);
    int c = (index / (H * W)) % C;

    float mean_val = mean[n * C + c];
    float var_val = var[n * C + c];

    float gamma_c = gamma[c];
    float beta_c = beta[c];

    float x_val = x[index];
    float y_val = gamma_c * (x_val - mean_val) / sqrtf(var_val + epsilon) + beta_c;
    y[index] = y_val;
}