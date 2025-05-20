#include "custom_56_conv_std_2d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_std_2d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
    ) {
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    int groups = 1;
    int kernel_h = 3;
    int kernel_w = 5;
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

    int N = input_contiguous.size(0);
    int C_in = input_contiguous.size(1);
    int H_in = input_contiguous.size(2);
    int W_in = input_contiguous.size(3);
    int C_out = weight.size(0);

    int H_out = (H_in + 2 * padding - dilation * (kernel_h - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_w - 1) - 1) / stride + 1;

    auto output = torch::zeros({N, C_out, H_out, W_out}, input_contiguous.options());

    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    int total_threads = N * C_out * H_out * W_out;
    int threads_per_block = 256;
    int blocks = (total_threads + threads_per_block - 1) / threads_per_block;

    LaunchMluKernel(conv_std_2d_asymm_inp_asymm_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    N, C_in, H_in, W_in, 
    C_out, H_out, W_out, 
    kernel_h, kernel_w, stride, padding, dilation, groups
    );

    return output;

}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_std_2d_asymm_inp_asymm_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_std_2d_asymm_inp_asymm_mlu"),
        TORCH_FN(conv_std_2d_asymm_inp_asymm_mlu));
}