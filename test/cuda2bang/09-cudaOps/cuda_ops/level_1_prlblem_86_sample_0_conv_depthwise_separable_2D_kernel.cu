__global__ void conv_depthwise_separable_2d_kernel(
    float* input,
    float* weight,
    float* bias,
    float* output,
    int batch,
    int channels,
    int in_h, int in_w,
    int out_h, int out_w,
    int k,
    int stride,
    int padding,
    int dilation) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch * channels * out_h * out_w;
    const int num_threads = gridDim.x * blockDim.x;

    int idx = thread_id;
    
    const int ow = idx % out_w;
    const int oh = (idx / out_w) % out_h;
    const int c = (idx / (out_w * out_h)) % channels;
    const int n = idx / (out_w * out_h * channels);

    float sum = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            const int ih = oh * stride - padding + i * dilation;
            const int iw = ow * stride - padding + j * dilation;
            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                sum += input[n * channels * in_h * in_w + c * in_h * in_w + ih * in_w + iw] *
                        weight[c * k * k + i * k + j];
            }
        }
    }
    if (bias != nullptr) {
        sum += bias[c];
    }
    output[idx] = sum;
}