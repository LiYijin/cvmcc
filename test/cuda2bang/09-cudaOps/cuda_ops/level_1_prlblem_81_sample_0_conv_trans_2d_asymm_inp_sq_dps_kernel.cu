#include <cuda_runtime.h>

__global__ void conv_trans_2d_asymm_in_sq_dps_kernel(
    const float *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, float *__restrict__ output, int batch_size,
    int in_channels, int out_channels, int in_height, int in_width,
    int kernel_size, int out_height, int out_width, int stride, int padding,
    int dilation) {

  // Decode the linear index into output tensor coordinates (b, o, out_h, out_w)
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int total = batch_size * out_channels * out_height * out_width;
  if (index >= total)
    return;

  int w_out = index % out_width;
  int temp = index / out_width;
  int h_out = temp % out_height;
  temp /= out_height;
  int o = temp % out_channels;
  int b = temp / out_channels;

  // Start with bias for the output channel
  float result = bias[o];

  // Manually unroll the loops for kernel height and width
  for (int c = 0; c < in_channels; c++) {
    for (int p = 0; p < kernel_size; p++) {
      int h_unscaled = h_out + padding - p * dilation;
      if (h_unscaled % stride != 0)
        continue;
      int h_in = h_unscaled / stride;
      if (h_in < 0 || h_in >= in_height)
        continue;
      for (int q = 0; q < kernel_size; q++) {
        int w_unscaled = w_out + padding - q * dilation;
        if (w_unscaled % stride != 0)
          continue;
        int w_in = w_unscaled / stride;
        if (w_in < 0 || w_in >= in_width)
          continue;

        int input_idx =
            ((b * in_channels + c) * in_height + h_in) * in_width + w_in;
        int weight_idx =
            ((c * out_channels + o) * kernel_size + p) * kernel_size + q;
        result += input[input_idx] * weight[weight_idx];
      }
    }
  }

  int output_idx =
      ((b * out_channels + o) * out_height + h_out) * out_width + w_out;
  output[output_idx] = result;
}