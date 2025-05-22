// Reuse common indexing calculations for efficiency
__device__ inline bool compute_input_position(int out_pos, int k, int stride, int dilation, int padding, int L_in, int* in_pos) {
    *in_pos = out_pos * stride + k * dilation - padding;
    return (*in_pos >= 0) && (*in_pos < L_in);
}

__device__ inline int get_weight_index(int out_ch, int local_in_ch, int K, int group_size_in, int k) {
    return out_ch * (group_size_in * K) + local_in_ch * K + k;
}

// Kernel to reduce warp divergence with loop unrolling
__global__ void conv_std_1d_kernel(
    float* x,
    float* w,
    float* bias,
    float* y,
    int N,
    int C_in,
    int L_in,
    int C_out,
    int K,
    int stride,
    int padding,
    int dilation,
    int groups,
    int L_out,
    int group_size_in,
    int group_size_out
) {
    // Compute thread indices
    int out_pos = blockIdx.x * blockDim.x + threadIdx.x;
    int out_ch = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.z;

    if (n >= N || out_ch >= C_out || out_pos >= L_out) return;

    int group_idx = out_ch / group_size_out;
    int base = out_pos * stride - padding;
    float val = 0.0f;

    for (int local_in_ch = 0; local_in_ch < group_size_in; ++local_in_ch) {
        int in_ch = group_idx * group_size_in + local_in_ch;

        for (int k = 0; k < K; ++k) {
            int in_pos = out_pos * stride + k * dilation - padding;
            const float x_val = (in_pos >= 0 && in_pos < L_in) ? x[n * C_in * L_in + in_ch * L_in + in_pos] : 0.0f;
            const float w_val = w[out_ch * (group_size_in * K) + local_in_ch * K + k];
            val += x_val * w_val;
        }
    }

    if (bias) val += bias[out_ch];

    y[n * C_out * L_out + out_ch * L_out + out_pos] = val;
}