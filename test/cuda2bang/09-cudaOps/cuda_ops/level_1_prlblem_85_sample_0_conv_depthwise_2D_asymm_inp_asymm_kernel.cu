__global__ void conv_depthwise_2d_asymm_inp_asymm_kernel(
    float* input,
    float* weight,
    float* bias,
    float* output,
    int batch,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int kernel_h,
    int stride,
    int padding,
    int dilation)
{
    // Calculate position in output tensor
    int ow = threadIdx.x + blockIdx.x * blockDim.x;
    int oh = blockIdx.y % out_h;
    int c = blockIdx.y / out_h;
    int b = blockIdx.z;

    if (ow < out_w && c < channels && b < batch) {
        float sum = 0.0f;

        // Loop over kernel height dimension with explicit unrolling
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = oh * stride - padding + kh * dilation;
            int iw = ow * stride - padding;
            
            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                int input_idx = ((b * channels + c) * in_h + ih) * in_w + iw;
                int weight_idx = c * kernel_h + kh;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
        
        sum += bias[c];
        output[((b * channels + c) * out_h + oh) * out_w + ow] = sum;
    }
}