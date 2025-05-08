#include "custom_66_conv_std_3d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_std_3d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int stride_d = 1;
    int stride_h = 1;
    int stride_w = 1;

    int padding_d = 1;
    int padding_h = 1;
    int padding_w = 1;

    int dilation_d = 1;
    int dilation_h = 1;
    int dilation_w = 1;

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
    int depth_in = input_contiguous.size(2);
    int height_in = input_contiguous.size(3);
    int width_in = input_contiguous.size(4);

    int out_channels = weight_contiguous.size(0);
    int kernel_d = weight_contiguous.size(2);
    int kernel_h = weight_contiguous.size(3);
    int kernel_w = weight_contiguous.size(4);

    int depth_out = (depth_in + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int height_out = (height_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int width_out = (width_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = at::zeros({batch_size, out_channels, depth_out, height_out, width_out}, input_contiguous.options());

    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    auto elem_num = input_contiguous.numel();
    conv_std_3d_asymm_inp_asymm_kernel_entry(
        reinterpret_cast<float*>(input_ptr),
        reinterpret_cast<float*>(weight_ptr),
        reinterpret_cast<float*>(bias_ptr),
        reinterpret_cast<float*>(output_ptr),
        batch_size,
        in_channels,
        out_channels,
        depth_in,
        height_in,
        width_in,
        depth_out,
        height_out,
        width_out,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w,
        groups, elem_num
    );

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_std_3d_asymm_inp_asymm_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_std_3d_asymm_inp_asymm_mlu"),
        TORCH_FN(conv_std_3d_asymm_inp_asymm_mlu));
}