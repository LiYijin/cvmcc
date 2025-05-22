#include "custom_79_conv_trans_1d_asymm_inp_sq_psd_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_trans_1d_asymm_inp_sq_psd_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int stride = 2;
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
    int input_length = input_contiguous.size(2);
    int out_channels = weight_contiguous.size(1);
    int kernel_size = weight_contiguous.size(2);

    int output_length = (input_length - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
    auto output = at::zeros({batch_size, out_channels, output_length}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    int num_output_elements = batch_size * out_channels * output_length;
    int threads_per_block = 256;
    int num_blocks = (num_output_elements + threads_per_block - 1) / threads_per_block;

    LaunchMluKernel(conv_trans_1d_asymm_inp_sq_psd_kernel, 
    {num_blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size,
    in_channels,
    out_channels,
    input_length,
    output_length,
    kernel_size,
    stride,
    padding,
    dilation);

    return output;
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_trans_1d_asymm_inp_sq_psd_mlu(Tensor input,Tensor weight,Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_trans_1d_asymm_inp_sq_psd_mlu"),
        TORCH_FN(conv_trans_1d_asymm_inp_sq_psd_mlu));
}
    