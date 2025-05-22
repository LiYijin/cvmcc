#include "custom_67_conv_std_3d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_std_1d_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int stride = 1;
    int padding = 0;
    int dilation = 1;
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

    const int N = input_contiguous.size(0);
    const int C_in = input_contiguous.size(1);
    const int L_in = input_contiguous.size(2);
    const int C_out = weight_contiguous.size(0);
    const int K = weight_contiguous.size(2);

    const int L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    auto output = torch::empty({N, C_out, L_out}, input_contiguous.options());

    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    const int group_size_in = C_in / groups;
    const int group_size_out = C_out / groups;

    // Configure grid and block dimensions
    // dim3 block(32, 4);  // 128 threads/block
    // dim3 grid((L_out + block.input - 1) / block.input, (C_out + block.output - 1) / block.output, N);

    LaunchMluKernel(conv_std_1d_kernel, 
    {L_out, C_out, N}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    N, C_in, L_in, C_out, K,
    stride, padding, dilation, groups, L_out,
    group_size_in, group_size_out);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_std_1d_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_std_1d_mlu"),
        TORCH_FN(conv_std_1d_mlu));
}