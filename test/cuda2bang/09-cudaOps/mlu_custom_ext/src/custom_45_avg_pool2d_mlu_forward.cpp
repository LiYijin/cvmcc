#include "custom_45_avg_pool2d_mlu_forward.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor avg_pool2d_mlu_forward(torch::Tensor input) {
    int kernel_size = 3;
    int stride = 3;
    int padding = 0;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();
    
    auto N = input_contiguous.size(0);
    auto C = input_contiguous.size(1);
    auto H_in = input_contiguous.size(2);
    auto W_in = input_contiguous.size(3);
    
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = at::zeros({N, C, H_out, W_out}, input_contiguous.options());
    
    int total = N * C * H_out * W_out;
    
    const int threads = 1024;
    const int blocks = (total + threads - 1) / threads;
    
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    auto elem_num = input_contiguous.numel();
    avg_pool2d_kernel_entry(
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(output_ptr),
    N, C, H_in, W_in,
    H_out, W_out,
    kernel_size, stride, padding, elem_num);
    
    return output;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("avg_pool2d_mlu_forward(Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::avg_pool2d_mlu_forward"),
        TORCH_FN(avg_pool2d_mlu_forward));
}
    