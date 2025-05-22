#include "custom_58_conv_trans_3d_asymm_inp_asymm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor conv_trans_3d_asymm_inp_asymm_mlu(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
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
    // Get input dimensions
    const int N = input_contiguous.size(0);
    const int C_in = input_contiguous.size(1);
    const int D_in = input_contiguous.size(2);
    const int H_in = input_contiguous.size(3);
    const int W_in = input_contiguous.size(4);

    // kernel_size = (3, 5, 7)  # Asymmetric kernel size
    // stride = (1, 1, 1)
    // padding = (0, 0, 0)
    // output_padding = (0, 0, 0)
    // groups = 1
    // Get kernel dimensions from weight tensor
    const int kD = 3;
    const int kH = 5;
    const int kW = 7;

    // Stride and padding
    const int stride_d = 1;
    const int stride_h = 1;
    const int stride_w = 1;

    const int pad_d = 0;
    const int pad_h = 0;
    const int pad_w = 0;

    const int out_pad_d = 0;
    const int out_pad_h = 0;
    const int out_pad_w = 0;

    const int groups = 1;

    // Compute output dimensions (assuming dilation = 1):
    const int D_out = (D_in - 1) * stride_d - 2 * pad_d + kD + out_pad_d;
    const int H_out = (H_in - 1) * stride_h - 2 * pad_h + kH + out_pad_h;
    const int W_out = (W_in - 1) * stride_w - 2 * pad_w + kW + out_pad_w;

    // Calculate C_out from weight shape
    const int output_channels_per_group = weight_contiguous.size(1);
    const int C_out = output_channels_per_group * groups;

    // Create output tensor
    auto output = at::zeros({N, C_out, D_out, H_out, W_out}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    // Total number of output elements
    int totalElements = N * C_out * D_out * H_out * W_out;

    // Launch configuration: use a flat 1D grid-stride loop
    int blockSize = 256;
    int blocks = (totalElements + blockSize - 1) / blockSize;

    LaunchMluKernel(conv_transposed_3d_asymm_inp_asymm_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(weight_ptr),
    reinterpret_cast<float*>(bias_ptr),
    reinterpret_cast<float*>(output_ptr),
    totalElements,
    N, C_in, D_in, H_in, W_in,
    C_out,
    kD, kH, kW,
    stride_d, stride_h, stride_w,
    pad_d, pad_h, pad_w,
    D_out, H_out, W_out,
    groups);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("conv_trans_3d_asymm_inp_asymm_mlu(Tensor input, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::conv_trans_3d_asymm_inp_asymm_mlu"),
        TORCH_FN(conv_trans_3d_asymm_inp_asymm_mlu));
}