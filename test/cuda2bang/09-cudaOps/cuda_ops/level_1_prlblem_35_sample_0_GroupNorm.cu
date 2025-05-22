#include <cuda_runtime.h>

__global__ void compute_mean_var_kernel_(
    float* input,
    float* mean,
    float* var,
    int N, int C, int H, int W, int groups
) {
    int idx = blockIdx.x;
    int b = idx / groups;
    int g = idx % groups;
    
    int total = N * C * H * W;
    if (idx >= total) return;

    int channels_per_group = C / groups;
    int group_size = channels_per_group * H * W;

    float sum = 0.0f;
    float sq_sum = 0.0f;

    for (int c = g * channels_per_group; c < (g + 1) * channels_per_group; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = b * C * H * W + c * H * W + h * W + w;
                float x = input[idx];
                sum += x;
                sq_sum += x * x;
            }
        }
    }

    float mean_val = sum / group_size;
    float var_val = sq_sum / group_size - mean_val * mean_val;

    mean[b * groups + g] = mean_val;
    var[b * groups + g] = var_val;
}

__global__ void group_norm_kernel(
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
