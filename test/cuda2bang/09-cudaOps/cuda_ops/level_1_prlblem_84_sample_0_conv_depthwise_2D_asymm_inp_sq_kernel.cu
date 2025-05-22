__global__ void conv_depthwise_2d_asymm_inp_sq_kernel(
    float* x,
    float* w,
    float* b,
    float* out,
    const int batch_size,
    const int in_channels,
    const int in_height,
    const int in_width,
    const int kernel_size,
    const int out_height,
    const int out_width,
    const int stride,
    const int padding) {

    int w_out_idx = threadIdx.x + blockIdx.x * blockDim.x;
    int h_out_idx = threadIdx.y + blockIdx.y * blockDim.y;
    int c = blockIdx.z % in_channels;
    int n = blockIdx.z / in_channels;

    if (w_out_idx >= out_width || h_out_idx >= out_height || n >= batch_size)
        return;

    float value = 0;
    int h_in_start = h_out_idx * stride - padding;
    int w_in_start = w_out_idx * stride - padding;

    // Manual unrolling for the common 3x3 kernel case
    if (kernel_size == 3) {
        int h_in, w_in, x_index, w_index;
        // First row (kh = 0)
        h_in = h_in_start + 0;
        if (h_in >= 0 && h_in < in_height) {
            // Column 0
            w_in = w_in_start + 0;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 0;
                value += x[x_index] * w[w_index];
            }
            // Column 1
            w_in = w_in_start + 1;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 1;
                value += x[x_index] * w[w_index];
            }
            // Column 2
            w_in = w_in_start + 2;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 2;
                value += x[x_index] * w[w_index];
            }
        }
        // Second row (kh = 1)
        h_in = h_in_start + 1;
        if (h_in >= 0 && h_in < in_height) {
            // Column 0
            w_in = w_in_start + 0;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 3;
                value += x[x_index] * w[w_index];
            }
            // Column 1
            w_in = w_in_start + 1;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 4;
                value += x[x_index] * w[w_index];
            }
            // Column 2
            w_in = w_in_start + 2;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 5;
                value += x[x_index] * w[w_index];
            }
        }
        // Third row (kh = 2)
        h_in = h_in_start + 2;
        if (h_in >= 0 && h_in < in_height) {
            // Column 0
            w_in = w_in_start + 0;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 6;
                value += x[x_index] * w[w_index];
            }
            // Column 1
            w_in = w_in_start + 1;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 7;
                value += x[x_index] * w[w_index];
            }
            // Column 2
            w_in = w_in_start + 2;
            if (w_in >= 0 && w_in < in_width) {
                x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                w_index = (c * 9) + 8;
                value += x[x_index] * w[w_index];
            }
        }
    } else {
        // Fallback for other kernel sizes, with loop unrolling pragma for inner loops
        int kh_start = (h_in_start < 0) ? -h_in_start : 0;
        int kh_end = (in_height - h_in_start < kernel_size) ? (in_height - h_in_start) : kernel_size;
        int kw_start = (w_in_start < 0) ? -w_in_start : 0;
        int kw_end = (in_width - w_in_start < kernel_size) ? (in_width - w_in_start) : kernel_size;
        #pragma unroll
        for (int kh = kh_start; kh < kh_end; kh++) {
            int h_in = h_in_start + kh;
            #pragma unroll
            for (int kw = kw_start; kw < kw_end; kw++) {
                int w_in = w_in_start + kw;
                int x_index = ((n * in_channels + c) * in_height + h_in) * in_width + w_in;
                int w_index = (c * kernel_size * kernel_size) + (kh * kernel_size + kw);
                value += x[x_index] * w[w_index];
            }
        }
    }

    value += b[c];
    int out_idx = ((n * in_channels + c) * out_height + h_out_idx) * out_width + w_out_idx;
    out[out_idx] = value;
}