// Fallback kernel for general stride (uses original global memory access)
__global__ void conv_trans_1d_d_kernel(
    const float* __restrict__ x,       // [N, C_in, L_in]
    const float* __restrict__ weight,  // [C_in, C_out, K_w]
    const float* __restrict__ bias,    // [C_out] or nullptr
    float* __restrict__ y,             // [N, C_out, L_out]
    int N, int C_in, int C_out, int L_in, int L_out, int K_w,
    int stride, int padding, int dilation)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * L_out;
    if (index >= total_elements) return;

    int l_out = index % L_out;
    int c_out = (index / L_out) % C_out;
    int n = index / (L_out * C_out);

    float value = (bias != nullptr) ? bias[c_out] : 0.0f;
    
    for (int c = 0; c < C_in; ++c) {
        for (int k = 0; k < K_w; ++k) {
            int l_in_nom = l_out + padding - k * dilation;
            if (l_in_nom % stride == 0) {
                int l_in = l_in_nom / stride;
                if (l_in >= 0 && l_in < L_in) {
                    float x_val = x[n * C_in * L_in + c * L_in + l_in];
                    float w_val = weight[c * C_out * K_w + c_out * K_w + k];
                    value += x_val * w_val;
                }
            }
        }
    }
    y[n * C_out * L_out + c_out * L_out + l_out] = value;
}