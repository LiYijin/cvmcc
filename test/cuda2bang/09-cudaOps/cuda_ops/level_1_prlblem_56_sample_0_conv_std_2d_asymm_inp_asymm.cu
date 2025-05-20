#include <cuda_runtime.h>

__global__ void conv_std_2d_asymm_inp_asymm_kernel(
    float* input,
    float* weight,
    float* bias,
    float* output,
    int batch,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride,
    int padding,
    int dilation,
    int groups) {

    int total = batch * out_channels * out_height * out_width;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int ow = idx % out_width;
    int tmp = idx / out_width;
    int oh = tmp % out_height;
    tmp = tmp / out_height;
    int oc = tmp % out_channels;
    int b = tmp / out_channels;

    // For grouped convolution
    int group_in_channels = in_channels / groups;
    int out_channels_per_group = out_channels / groups;
    int group_idx = oc / out_channels_per_group;
    int input_channel_offset = group_idx * group_in_channels;

    float sum = (bias != nullptr) ? bias[oc] : 0.0f;

    for (int ic = 0; ic < group_in_channels; ic++) {
        int input_channel = input_channel_offset + ic;
        for (int kh = 0; kh < kernel_h; kh++) {
            int h_in = oh * stride - padding + kh * dilation;
            if (h_in < 0 || h_in >= in_height) continue;
            for (int kw = 0; kw < kernel_w; kw++) {
                int w_in = ow * stride - padding + kw * dilation;
                if (w_in < 0 || w_in >= in_width) continue;
                int input_index = ((b * in_channels + input_channel) * in_height + h_in) * in_width + w_in;
                int weight_index = ((oc * group_in_channels + ic) * kernel_h + kh) * kernel_w + kw;
                sum += input[input_index] * weight[weight_index];
            }
        }
    }
    output[idx] = sum;
}