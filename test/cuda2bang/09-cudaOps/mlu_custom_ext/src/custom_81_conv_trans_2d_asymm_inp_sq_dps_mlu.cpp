#include "custom_81_conv_trans_2d_asymm_inp_sq_dps_mlu.h"
#include "ATen/Tensor.h"
#include "aten/utils/cnnl_util.h"
#include "aten/utils/tensor_util.h"
#include "framework/core/mlu_guard.h"
#include "mlu/gen_kernels.h"
#include "torch/library.h"
#include "torch/script.h"

using namespace torch_mlu;

torch::Tensor conv_trans_2d_asymm_inp_sq_dps_mlu(torch::Tensor input,
                                                 torch::Tensor weight,
                                                 torch::Tensor bias) {

  int stride = 5;
  int padding = 1;
  int dilation = 2;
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

  int batch_size = input_contiguous.size(0);
  int in_channels = input_contiguous.size(1);
  int in_height = input_contiguous.size(2);
  int in_width = input_contiguous.size(3);

  int out_channels = weight_contiguous.size(1);
  int kernel_size = weight_contiguous.size(2); // assume square kernel

  int out_height =
      (in_height - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
  int out_width =
      (in_width - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;

  int total_threads = batch_size * out_channels * out_height * out_width;
  int threads = 256;
  int blocks = (total_threads + threads - 1) / threads;

  auto output = at::zeros({batch_size, out_channels, out_height, out_width},
                          input_contiguous.options());

  auto output_contiguous = torch_mlu::cnnl_contiguous(output);
  auto output_impl = getMluTensorImpl(output_contiguous);
  auto output_ptr = output_impl->mlu_data_ptr();
  LaunchMluKernel(conv_trans_2d_asymm_in_sq_dps_kernel,
                  {blocks, 1, 1},
                  reinterpret_cast<float *>(input_ptr),
                  reinterpret_cast<float *>(weight_ptr),
                  reinterpret_cast<float *>(bias_ptr),
                  reinterpret_cast<float *>(output_ptr), batch_size,
                  in_channels, out_channels, in_height, in_width, kernel_size,
                  out_height, out_width, stride, padding, dilation);

  return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
  m.def("conv_trans_2d_asymm_inp_sq_dps_mlu(Tensor input,Tensor weight,Tensor "
        "bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
  m.impl(TORCH_SELECTIVE_NAME(
             "mlu_custom_ext::conv_trans_2d_asymm_inp_sq_dps_mlu"),
         TORCH_FN(conv_trans_2d_asymm_inp_sq_dps_mlu));
}
