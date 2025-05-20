#include <cuda_runtime.h>

__global__ void conv_pointwise_2d_kernel(
    float* x,
    float* weight,
    float* bias,
    float* output,
    int B,
    int IC,
    int OC,
    int H,
    int W
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = B * OC * H * W;
    
    // Decompose linear tid into 4D tensor coordinates
    const int w = tid % W;
    const int h = (tid / W) % H;
    const int oc = (tid / (W * H)) % OC;
    const int b = tid / (W * H * OC);

    float sum = 0.0f;
    
    // 1x1 convolution equivalent to matmul over channels
    for (int ic = 0; ic < IC; ++ic) {
        const int x_offset = b * IC * H * W + ic * H * W + h * W + w;
        const int w_offset = oc * IC + ic;
        sum += x[x_offset] * weight[w_offset];
    }
    
    // Handle optional bias
    output[tid] = bias ? sum + bias[oc] : sum;
}