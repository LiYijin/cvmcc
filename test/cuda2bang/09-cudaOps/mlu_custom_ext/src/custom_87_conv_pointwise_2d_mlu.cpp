#include "custom_87_conv_pointwise_2d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_pointwise_2d_mlu(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias
) {
    const torch_mlu::mlu::MLUGuard device_guard(x.device());
    auto x_contiguous = torch_mlu::cnnl_contiguous(x);
    auto x_impl = getMluTensorImpl(x_contiguous);
    auto x_ptr = x_impl->mlu_data_ptr();
    const int B = x_contiguous.size(0);
    const int IC = x_contiguous.size(1);
    const int H = x_contiguous.size(2);
    const int W = x_contiguous.size(3);
    const int OC = weight.size(0);

    auto weight_contiguous = torch_mlu::cnnl_contiguous(weight);
    auto weight_impl = getMluTensorImpl(weight_contiguous);
    auto weight_ptr = weight_impl->mlu_data_ptr();

    auto bias_contiguous = torch_mlu::cnnl_contiguous(bias);
    auto bias_impl = getMluTensorImpl(bias_contiguous);
    auto bias_ptr = bias_impl->mlu_data_ptr();

    auto output = torch::empty({B, OC, H, W}, x_contiguous.options());

    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    const int threads = 256;
    const int blocks = (B * OC * H * W + threads - 1) / threads;
    
    LaunchMluKernel(conv_pointwise_2d_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(x_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    B, IC, OC, H, W);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_pointwise_2d_mlu(Tensor x,Tensor weight,Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_pointwise_2d_mlu"),
        TORCH_FN(conv_pointwise_2d_mlu));
}