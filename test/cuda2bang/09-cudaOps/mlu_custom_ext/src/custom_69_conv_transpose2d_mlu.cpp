#include "custom_69_conv_transposed_2d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_transposed_2d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    std::tuple<int, int> stride,
    std::tuple<int, int> padding,
    std::tuple<int, int> output_padding,
    std::tuple<int, int> dilation,
    int groups
) {

    std::tuple<int, int> stride (1, 1);
    std::tuple<int, int> padding (0, 0);
    std::tuple<int, int> output_padding (0, 0);
    std::tuple<int, int> dilation (1, 1);
    int groups = 1;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();
    auto weight_contiguous = torch_mlu::cnnl_contiguous(weight);
    auto weight_impl = getMluTensorImpl(weight_contiguous);
    auto weight_ptr = weight_impl->mlu_data_ptr();
    
    const int batch_size = input_contiguous.size(0);
    const int in_channels = input_contiguous.size(1);
    const int height_in = input_contiguous.size(2);
    const int width_in = input_contiguous.size(3);
    
    const int out_channels = weight_contiguous.size(1) * groups;
    const int kernel_h = weight_contiguous.size(2);
    const int kernel_w = weight_contiguous.size(3);
    
    const auto [stride_h, stride_w] = stride;
    const auto [padding_h, padding_w] = padding;
    const auto [out_padding_h, out_padding_w] = output_padding;
    const auto [dilation_h, dilation_w] = dilation;
    
    const int height_out = (height_in - 1) * stride_h - 2 * padding_h +
    dilation_h * (kernel_h - 1) + out_padding_h + 1;
    const int width_out = (width_in - 1) * stride_w - 2 * padding_w +
    dilation_w * (kernel_w - 1) + out_padding_w + 1;
    
    auto output = at::zeros({batch_size, out_channels, height_out, width_out},
    input_contiguous.options());
    
    const //dim3 blocks(width_out, height_out, batch_size * out_channels);
    const //dim3 threads(1);
    
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    auto elem_num = input_contiguous.numel();
    conv_transposed_2d_asymm_inp_asymm_kernel_entry(
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size,
    in_channels,
    out_channels,
    height_in,
    width_in,
    height_out,
    width_out,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    padding_h,
    padding_w,
    out_padding_h,
    out_padding_w,
    dilation_h,
    dilation_w,
    groups
    , elem_num);
    
    return output;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_transposed_2d_asymm_inp_asymm_mlu(
    Tensor input,
    Tensor weight
) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_transposed_2d_asymm_inp_asymm_mlu"),
        TORCH_FN(conv_transposed_2d_asymm_inp_asymm_mlu));
}
    