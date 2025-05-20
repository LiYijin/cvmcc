#include "custom_46_avg_pool3d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor avg_pool3d_mlu(torch::Tensor input) {
    int kernel_size = 3;
    int stride = 2;
    int padding = 0;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();

    int batch_size = input_contiguous.size(0);
    int channels   = input_contiguous.size(1);
    int in_d       = input_contiguous.size(2);
    int in_h       = input_contiguous.size(3);
    int in_w       = input_contiguous.size(4);

    int out_d = (in_d + 2 * padding - kernel_size) / stride + 1;
    int out_h = (in_h + 2 * padding - kernel_size) / stride + 1;
    int out_w = (in_w + 2 * padding - kernel_size) / stride + 1;

    auto output = at::empty({batch_size, channels, out_d, out_h, out_w}, input_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    int block = 1;

    LaunchMluKernel(avg_pool3d_forward_kernel, 
    {(out_w + block - 1) / block, (out_h + block - 1) / block, (batch_size * channels * out_d + block - 1) / block}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size, channels,
    in_d, in_h, in_w,
    out_d, out_h, out_w,
    kernel_size, stride, padding);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("avg_pool3d_mlu(Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::avg_pool3d_mlu"),
        TORCH_FN(avg_pool3d_mlu));
}