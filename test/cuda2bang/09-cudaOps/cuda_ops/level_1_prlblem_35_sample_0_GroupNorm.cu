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
    float* input,
    float* mean,
    float* var,
    float* gamma,
    float* beta,
    float* output,
    int N, int C, int H, int W, int groups,
    float epsilon
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * H * W;

    if (idx >= total) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int b = idx / (C * H * W);

    int channels_per_group = C / groups;
    int g = c / channels_per_group;

    float mean_val = mean[b * groups + g];
    float var_val = var[b * groups + g];

    float x = input[idx];
    float x_hat = (x - mean_val) / sqrtf(var_val + epsilon);
    float y = x_hat * gamma[c] + beta[c];

    output[idx] = y;
}
