#include "custom_86_conv_depthwise_separable_2d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_depthwise_separable_2d_mlu(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor pointwise_weight,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias) {
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();

    auto depthwise_weight_contiguous = torch_mlu::cnnl_contiguous(depthwise_weight);
    auto depthwise_weight_impl = getMluTensorImpl(depthwise_weight_contiguous);
    auto depthwise_weight_ptr = depthwise_weight_impl->mlu_data_ptr();

    auto pointwise_weight_contiguous = torch_mlu::cnnl_contiguous(pointwise_weight);
    auto pointwise_weight_impl = getMluTensorImpl(pointwise_weight_contiguous);
    auto pointwise_weight_ptr = pointwise_weight_impl->mlu_data_ptr();

    auto depthwise_bias_contiguous = torch_mlu::cnnl_contiguous(depthwise_bias);
    auto depthwise_bias_impl = getMluTensorImpl(depthwise_bias_contiguous);
    auto depthwise_bias_ptr = depthwise_bias_impl->mlu_data_ptr();

    auto pointwise_bias_contiguous = torch_mlu::cnnl_contiguous(pointwise_bias);
    auto pointwise_bias_impl = getMluTensorImpl(pointwise_bias_contiguous);
    auto pointwise_bias_ptr = pointwise_bias_impl->mlu_data_ptr();

    const int batch = input_contiguous.size(0);
    const int in_channels = input_contiguous.size(1);
    const int in_h = input_contiguous.size(2);
    const int in_w = input_contiguous.size(3);
    const int k = depthwise_weight_contiguous.size(2);
    const int out_h = (in_h + 2 * padding - dilation * (k - 1) - 1) / stride + 1;
    const int out_w = (in_w + 2 * padding - dilation * (k - 1) - 1) / stride + 1;

    auto depthwise_output = at::empty({batch, in_channels, out_h, out_w}, input_contiguous.options());
    auto depthwise_output_contiguous = torch_mlu::cnnl_contiguous(depthwise_output);
    auto depthwise_output_impl = getMluTensorImpl(depthwise_output_contiguous);
    auto depthwise_output_ptr = depthwise_output_impl->mlu_data_ptr();

    const int total_threads = 256;
    const int total_blocks = (batch * in_channels * out_h * out_w + total_threads - 1) / total_threads;

    LaunchMluKernel(conv_depthwise_separable_2d_kernel, 
    {total_blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(depthwise_weight_ptr),
    reinterpret_cast<float*>(depthwise_bias_ptr),
    reinterpret_cast<float*>(depthwise_output_ptr),
    batch, in_channels, in_h, in_w, out_h, out_w,
    k, stride, padding, dilation);

    const int out_channels = pointwise_weight_contiguous.size(0);
    auto output = at::empty({batch, out_channels, out_h, out_w}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    const int final_blocks = (batch * out_w * out_h * out_channels + total_threads - 1) / total_threads;

    LaunchMluKernel(conv_pointwise_2d_kernel, 
    {final_blocks, 1, 1}, 
    reinterpret_cast<float*>(depthwise_output_ptr),
    reinterpret_cast<float*>(pointwise_weight_ptr),
    reinterpret_cast<float*>(pointwise_bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch, in_channels, out_channels, out_h, out_w);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_depthwise_separable_2d_mlu(Tensor input, Tensor depthwise_weight, Tensor pointwise_weight, Tensor depthwise_bias, Tensor pointwise_bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_depthwise_separable_2d_mlu"),
        TORCH_FN(conv_depthwise_separable_2d_mlu));
}