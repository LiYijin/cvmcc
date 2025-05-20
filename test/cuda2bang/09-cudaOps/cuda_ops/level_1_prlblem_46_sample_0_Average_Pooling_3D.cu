#include <cuda.h>
#include <cuda_runtime.h>

// Combined optimized 3D average pooling kernel
__global__ void avg_pool3d_forward_kernel(
    float* __restrict__ input,
    float* __restrict__ output,
    int batch_size, int channels,
    int in_d, int in_h, int in_w,
    int out_d, int out_h, int out_w,
    int kernel_size, int stride, int padding) {

    // Map blockIdx.z to (n, c, d_out)
    int idx = blockIdx.z;
    int d_out = idx % out_d;
    idx /= out_d;
    int c = idx % channels;
    int n = idx / channels;

    // Compute output spatial coordinates
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    if (h_out >= out_h || w_out >= out_w) return;

    // Compute pooling window start indices (considering padding)
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Clamp pooling window boundaries to input dimensions
    int d_start_clamped = (d_start < 0) ? 0 : d_start;
    int h_start_clamped = (h_start < 0) ? 0 : h_start;
    int w_start_clamped = (w_start < 0) ? 0 : w_start;

    int d_end_clamped = (d_start + kernel_size > in_d) ? in_d : (d_start + kernel_size);
    int h_end_clamped = (h_start + kernel_size > in_h) ? in_h : (h_start + kernel_size);
    int w_end_clamped = (w_start + kernel_size > in_w) ? in_w : (w_start + kernel_size);

    float sum = 0.0f;

    // Precompute the base offset for the current (n, c) slice
    int input_channel_offset = ((n * channels + c) * in_d * in_h * in_w);

    // Loop over the 3D pooling window using efficient pointer arithmetic
    for (int d = d_start_clamped; d < d_end_clamped; d++) {
        for (int h = h_start_clamped; h < h_end_clamped; h++) {
            // Compute the row base pointer for the current d and h
            int row_index = input_channel_offset + (d * in_h + h) * in_w;
            int row_start_idx = row_index + w_start_clamped;
            int row_length = w_end_clamped - w_start_clamped;
            for (int i = 0; i < row_length; i++) {
                sum += input[row_start_idx + i];
            }
        }
    }

    // For count_include_pad=True, the divisor is always the full pooling volume
    int pool_volume = kernel_size * kernel_size * kernel_size;
    int output_index = (((n * channels + c) * out_d + d_out) * out_h + h_out) * out_w + w_out;
    output[output_index] = sum / static_cast<float>(pool_volume);
}