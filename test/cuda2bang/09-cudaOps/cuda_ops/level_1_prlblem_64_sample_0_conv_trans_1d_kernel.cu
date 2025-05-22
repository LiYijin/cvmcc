__global__ void conv_trans_1d_kernel(
  float* input, 
  float* weight,
  float* bias,  // Can be nullptr if not provided
  float* output,
  int batch_size,
  int in_channels,
  int out_channels,
  int input_width,
  int output_width,
  int kernel_size,
  int stride,
  int padding,
  int groups) {

  int b = blockIdx.x;             // batch index
  int o = blockIdx.y;             // output channel index
  int j = blockIdx.z * blockDim.x + threadIdx.x;  // output spatial position

  if (j >= output_width) return;

  int group_size_out = out_channels / groups;
  int group_in_channels = in_channels / groups;
  int g = o / group_size_out;
  int o_in_group = o % group_size_out;

  float sum = 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
      int i_val = j + padding - k;
      if (i_val % stride != 0) continue;
      int i_idx = i_val / stride;
      if (i_idx < 0 || i_idx >= input_width) continue;
      for (int ic = 0; ic < group_in_channels; ++ic) {
          int input_channel = g * group_in_channels + ic;
          int input_index = b * (in_channels * input_width) + input_channel * input_width + i_idx;
          int weight_index = (input_channel * group_size_out + o_in_group) * kernel_size + k;

          sum += input[input_index] * weight[weight_index];
      }
  }

  if (bias != nullptr) {
      sum += bias[o];
  }

  int output_index = b * (out_channels * output_width) + o * output_width + j;
  output[output_index] = sum;
}