#include "custom_44_avg_pool1d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor avg_pool1d_mlu(torch::Tensor x) {
    int kernel_size = 4;
    int stride = 2;
    int padding = 1;

    const torch_mlu::mlu::MLUGuard device_guard(x.device());
    auto x_contiguous = torch_mlu::cnnl_contiguous(x);
    auto x_impl = getMluTensorImpl(x_contiguous);
    auto x_ptr = x_impl->mlu_data_ptr();
    int batch_size = x_contiguous.size(0);
    int in_channels = x_contiguous.size(1);
    int input_length = x_contiguous.size(2);
    int output_length = (input_length + 2 * padding - kernel_size) / stride + 1;

    auto output = at::empty({batch_size, in_channels, output_length}, x_contiguous.options());
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    int threads = 256;

    LaunchMluKernel(avg_pool1d_kernel, 
    {(output_length + threads - 1) / threads, in_channels, batch_size}, 
    reinterpret_cast<float*>(x_ptr),
    reinterpret_cast<float*>(output_ptr),
    kernel_size,
    stride,
    padding,
    input_length,
    output_length,
    batch_size,
    in_channels);

    return output;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("avg_pool1d_mlu(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::avg_pool1d_mlu"),
        TORCH_FN(avg_pool1d_mlu));
}