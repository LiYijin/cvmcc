#include "custom_59_conv_std_3d_asymm_inp_sq_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_std_3d_asymm_inp_sq_mlu(
    torch::Tensor input,
    torch::Tensor weight)
{
    int stride_d = 1;
    int stride_h = 1;
    int stride_w = 1;

    int padding_d = 1;
    int padding_h = 1;
    int padding_w = 1;

    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();

    auto weight_contiguous = torch_mlu::cnnl_contiguous(weight);
    auto weight_impl = getMluTensorImpl(weight_contiguous);
    auto weight_ptr = weight_impl->mlu_data_ptr();

    int batch_size = input_contiguous.size(0);
    int in_channels = input_contiguous.size(1);
    int input_depth = input_contiguous.size(2);
    int input_height = input_contiguous.size(3);
    int input_width = input_contiguous.size(4);

    int out_channels = weight_contiguous.size(0);
    int kernel_depth = weight_contiguous.size(2);
    int kernel_height = weight_contiguous.size(3);
    int kernel_width = weight_contiguous.size(4);

    int out_depth = (input_depth + 2 * padding_d - kernel_depth) / stride_d + 1;
    int out_height = (input_height + 2 * padding_h - kernel_height) / stride_h + 1;
    int out_width = (input_width + 2 * padding_w - kernel_width) / stride_w + 1;

    auto output = at::zeros({batch_size, out_channels, out_depth, out_height, out_width}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    cnrtDim3_t blocks = {out_channels, batch_size, (out_depth * out_height * out_width + 1023) / 1024};
    LaunchMluKernel(conv_std_3d_asymm_inp_sq_kernel, 
    blocks, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size,
    in_channels,
    out_channels,
    input_depth,
    input_height,
    input_width,
    kernel_depth,
    kernel_height,
    kernel_width,
    stride_d,
    stride_h,
    stride_w,
    padding_d,
    padding_h,
    padding_w,
    out_depth,
    out_height,
    out_width);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_std_3d_asymm_inp_sq_mlu(Tensor input, Tensor weight) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_std_3d_asymm_inp_sq_mlu"),
        TORCH_FN(conv_std_3d_asymm_inp_sq_mlu));
}