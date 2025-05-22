#include <cuda.h>
#include <cuda_runtime.h>

// Device function that performs the convolution for one output element.
// This function encapsulates boundary checking and loop unrolling.
__device__ __forceinline__ float compute_conv1d_ds(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int b,
    int oc,
    int o,
    int in_channels,
    int in_size,
    int kernel_size,
    int stride,
    int dilation) {
  float sum = 0.0f;
  int start_pos = o * stride;
  int end_pos = start_pos + (kernel_size - 1) * dilation;

  // If the convolution window is fully in bounds, avoid per-element boundary checks
  if (end_pos < in_size) {
    for (int ic = 0; ic < in_channels; ++ic) {
      const float* x_ptr = x + b * (in_channels * in_size) + ic * in_size + start_pos;
      const float* w_ptr = weight + oc * (in_channels * kernel_size) + ic * kernel_size;
      #pragma unroll
      for (int k = 0; k < kernel_size; ++k) {
        sum += x_ptr[k * dilation] * w_ptr[k];
      }
    }
  } else {
    // In boundary cases, check each position
    for (int ic = 0; ic < in_channels; ++ic) {
      const float* x_ptr = x + b * (in_channels * in_size) + ic * in_size;
      const float* w_ptr = weight + oc * (in_channels * kernel_size) + ic * kernel_size;
      #pragma unroll
      for (int k = 0; k < kernel_size; ++k) {
        int pos = start_pos + k * dilation;
        if (pos < in_size) {
          sum += x_ptr[pos] * w_ptr[k];
        }
      }
    }
  }
  return sum;
}

// CUDA kernel that computes the 1D convolution using the modular device function above
__global__ void conv_std_1d_ds_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int B,
    int in_channels,
    int in_size,
    int out_channels,
    int kernel_size,
    int out_size,
    int stride,
    int dilation) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = B * out_channels * out_size;
  if (idx >= total_elements) return;

  // Decode the linear index into (b, oc, o)
  int o = idx % out_size;
  int tmp = idx / out_size;
  int oc = tmp % out_channels;
  int b = tmp / out_channels;

  // Compute the convolution using the modular device function
  float sum = compute_conv1d_ds(x, weight, b, oc, o, in_channels, in_size, kernel_size, stride, dilation);

  // Add bias if provided
  if (bias != nullptr) {
    sum += bias[oc];
  }

  int out_idx = b * (out_channels * out_size) + oc * out_size + o;
  output[out_idx] = sum;
}