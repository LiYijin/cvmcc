#include "custom_76_conv_std_1d_ds_mlu.h"
#include "ATen/Tensor.h"
#include "aten/utils/cnnl_util.h"
#include "aten/utils/tensor_util.h"
#include "framework/core/mlu_guard.h"
#include "mlu/gen_kernels.h"
#include "torch/library.h"
#include "torch/script.h"

using namespace torch_mlu;

torch::Tensor conv_std_1d_ds_mlu(torch::Tensor input, torch::Tensor weight,
                                 torch::Tensor bias) {

  int stride = 3;
  int dilation = 4;
  const torch_mlu::mlu::MLUGuard device_guard(input.device());
  auto input_contiguous = torch_mlu::cnnl_contiguous(input);
  auto input_impl = getMluTensorImpl(input_contiguous);
  auto input_ptr = input_impl->mlu_data_ptr();

  auto weight_contiguous = torch_mlu::cnnl_contiguous(weight);
  auto weight_impl = getMluTensorImpl(weight_contiguous);
  auto weight_ptr = weight_impl->mlu_data_ptr();

  auto bias_contiguous = torch_mlu::cnnl_contiguous(bias);
  auto bias_impl = getMluTensorImpl(bias_contiguous);
  auto bias_ptr = bias_impl->mlu_data_ptr();

  int B = input_contiguous.size(0);
  int in_channels = input_contiguous.size(1);
  int in_size = input_contiguous.size(2);
  int out_channels = weight_contiguous.size(0);
  int kernel_size = weight_contiguous.size(2);

  int out_size = (in_size - dilation * (kernel_size - 1) - 1) / stride + 1;

  auto output =
      at::empty({B, out_channels, out_size}, input_contiguous.options());
  auto output_contiguous = torch_mlu::cnnl_contiguous(output);
  auto output_impl = getMluTensorImpl(output_contiguous);
  auto output_ptr = output_impl->mlu_data_ptr();
  if (output.numel() == 0)
    return output;

  int total_elements = B * out_channels * out_size;
  int threads = 256;
  int blocks = (total_elements + threads - 1) / threads;

  LaunchMluKernel(conv_std_1d_ds_kernel, {blocks, 1, 1},
                  reinterpret_cast<float *>(input_ptr),
                  reinterpret_cast<float *>(weight_ptr),
                  reinterpret_cast<float *>(bias_ptr),
                  reinterpret_cast<float *>(output_ptr), B, in_channels,
                  in_size, out_channels, kernel_size, out_size, stride,
                  dilation);

  return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
  m.def("conv_std_1d_ds_mlu(Tensor input, Tensor weight, Tensor bias) -> "
        "Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
  m.impl(TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_std_1d_ds_mlu"),
         TORCH_FN(conv_std_1d_ds_mlu));
}