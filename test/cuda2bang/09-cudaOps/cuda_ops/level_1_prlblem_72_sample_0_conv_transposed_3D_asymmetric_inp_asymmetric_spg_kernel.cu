#include <cuda.h>
#include <cuda_runtime.h>

// Optimized CUDA kernel for 3D transposed convolution with loop unrolling
__global__ void conv_transposed_3d_asymm_inp_asymm_spg_kernel(
    float* input,
    float* weight,
    float* bias,
    float* output,
    int totalElements,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out,
    int kD, int kH, int kW,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int D_out, int H_out, int W_out,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Decode flat index into (n, c_out, d, h, w) coordinates
    int w = idx % W_out;
    int tmp = idx / W_out;
    int h = tmp % H_out;
    tmp /= H_out;
    int d = tmp % D_out;
    tmp /= D_out;
    int c_out = tmp % C_out;
    tmp /= C_out;
    int n = tmp; // remainder is the batch index

    // Determine group info
    int output_channels_per_group = C_out / groups;
    int group = c_out / output_channels_per_group;
    int c_out_in_group = c_out - group * output_channels_per_group;
    int input_channels_per_group = C_in / groups;

    // Initialize accumulator with bias if provided
    float out_val = (bias != nullptr) ? bias[c_out] : 0.0f;

    // For each kernel element, compute corresponding input coordinate
    // Loop unrolling
    #pragma unroll
    for (int r = 0; r < kD; r++) {
        int d_in_calc = d + pad_d - r;
        if (d_in_calc % stride_d != 0) continue;
        int d_in = d_in_calc / stride_d;
        if (d_in < 0 || d_in >= D_in) continue;
        
        #pragma unroll
        for (int s = 0; s < kH; s++) {
            int h_in_calc = h + pad_h - s;
            if (h_in_calc % stride_h != 0) continue;
            int h_in = h_in_calc / stride_h;
            if (h_in < 0 || h_in >= H_in) continue;
            
            #pragma unroll
            for (int t = 0; t < kW; t++) {
                int w_in_calc = w + pad_w - t;
                if (w_in_calc % stride_w != 0) continue;
                int w_in = w_in_calc / stride_w;
                if (w_in < 0 || w_in >= W_in) continue;

                // Sum over the input channels belonging to this group
                for (int c = 0; c < input_channels_per_group; c++) {
                    int actual_c_in = group * input_channels_per_group + c;
                    int input_index = (((n * C_in + actual_c_in) * D_in + d_in) * H_in + h_in) * W_in + w_in;
                    float in_val = input[input_index];
                    
                    // Weight index: weight shape (C_in, C_out/groups, kD, kH, kW)
                    int weight_index = ((actual_c_in * output_channels_per_group + c_out_in_group) * (kD * kH * kW))
                                        + (r * kH * kW + s * kW + t);
                    float w_val = weight[weight_index];
                    
                    out_val += in_val * w_val;
                }
            }
        }
    }
    
    output[idx] = out_val;
}