#include "custom_43_maxpool3d_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor maxpool3d_mlu(torch::Tensor input) {
    int kernel_size = 3;
    int stride = 2;
    int padding = 1;
    int dilation = 3;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();
    
    const int batch_size = input_contiguous.size(0);
    const int channels = input_contiguous.size(1);
    const int dim1 = input_contiguous.size(2);
    const int dim2 = input_contiguous.size(3);
    const int dim3 = input_contiguous.size(4);
    
    const int out_dim1 = (dim1 + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int out_dim2 = (dim2 + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int out_dim3 = (dim3 + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = at::zeros({batch_size, channels, out_dim1, out_dim2, out_dim3},
    input_contiguous.options());
    
    const int total_elements = batch_size * channels * out_dim1 * out_dim2 * out_dim3;
    const int threads = 256;
    const int blocks = (total_elements + threads - 1) / threads;
    
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    auto elem_num = input_contiguous.numel();
    maxpool3d_kernel_entry(
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size,
    channels,
    dim1,
    dim2,
    dim3,
    kernel_size,
    stride,
    padding,
    dilation,
    out_dim1,
    out_dim2,
    out_dim3
    , elem_num);
    
    return output;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("maxpool3d_mlu(Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::maxpool3d_mlu"),
        TORCH_FN(maxpool3d_mlu));
}
    