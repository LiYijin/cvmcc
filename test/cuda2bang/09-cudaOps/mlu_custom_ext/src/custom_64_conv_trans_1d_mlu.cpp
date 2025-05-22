#include "custom_64_conv_trans_1d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_trans_1d_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    int stride = 1;
    int padding = 0;
    int output_padding = 0;
    int groups = 1;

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
    int in_length = input_contiguous.size(2);
    int kernel_size = weight_contiguous.size(2);
    int out_channels_per_group = weight_contiguous.size(1);
    int out_channels = out_channels_per_group * groups;
    int out_length = (in_length - 1) * stride - 2 * padding + kernel_size + output_padding;

    auto output = at::zeros({batch_size, out_channels, out_length}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    // int total_output = batch_size * out_channels * out_length;
    // int threads = 256;
    // int blocks = (total_output + threads - 1) / threads;

    LaunchMluKernel(conv_trans_1d_kernel, 
        {batch_size, out_channels, out_length},
        reinterpret_cast<float*>(input_ptr),
        reinterpret_cast<float*>(weight_ptr),
        reinterpret_cast<float*>(bias_ptr),
        reinterpret_cast<float*>(output_ptr),
        batch_size,
        in_channels,
        out_channels,
        in_length,
        out_length,
        kernel_size,
        stride,
        padding,
        groups
    );

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_trans_1d_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_trans_1d_mlu"),
        TORCH_FN(conv_trans_1d_mlu));
}