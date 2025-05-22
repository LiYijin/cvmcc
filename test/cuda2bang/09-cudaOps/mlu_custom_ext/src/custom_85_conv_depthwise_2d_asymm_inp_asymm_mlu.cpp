#include "custom_85_conv_depthwise_2d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_depthwise_2d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias) {
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    int groups = 3;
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

    int batch = input_contiguous.size(0);
    int channels = input_contiguous.size(1);
    int in_h = input_contiguous.size(2);
    int in_w = input_contiguous.size(3);
    int kernel_h = weight_contiguous.size(2);

    int out_h = (in_h + 2 * padding - dilation * (kernel_h - 1) - 1) / stride + 1;
    int out_w = (in_w + 2 * padding - 1) / stride + 1;

    auto out = at::empty({batch, channels, out_h, out_w}, input_contiguous.options());
    auto out_contiguous = torch_mlu::cnnl_contiguous(out);
    auto out_impl = getMluTensorImpl(out_contiguous);
    auto out_ptr = out_impl->mlu_data_ptr();

    LaunchMluKernel(conv_depthwise_2d_asymm_inp_asymm_kernel, 
    {out_w, channels * out_h, batch}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(out_ptr),
    batch,
    channels,
    in_h,
    in_w,
    out_h,
    out_w,
    kernel_h,
    stride,
    padding,
    dilation
    );

    return out;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_depthwise_2d_asymm_inp_asymm_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_depthwise_2d_asymm_inp_asymm_mlu"),
        TORCH_FN(conv_depthwise_2d_asymm_inp_asymm_mlu));
}