#include "custom_51_argmax_dim1_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor argmax_dim1_mlu(torch::Tensor input) {
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();
    
    const auto batch_size = input_contiguous.size(0);
    const auto dim1 = input_contiguous.size(1);
    const auto dim2 = input_contiguous.size(2);
    
    // Allocate output tensor
    auto output = at::zeros({batch_size, dim2}, at::dtype(torch::kInt64).device(input_contiguous.device()));
    auto output_impl = getMluTensorImpl(output);
    auto output_ptr = output_impl->mlu_data_ptr();
    
    // Launch the CUDA kernel
    //dim3 block(256);
    //dim3 grid(batch_size, (dim2 + block.x - 1) / block.x);
    
    int64_t blocks = input_contiguous.numel() / 256;
    LaunchMluKernel(argmax_dim1_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<int64_t*>(output_ptr),
    batch_size,
    dim1,
    dim2);
    
    return output;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("argmax_dim1_mlu(Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::argmax_dim1_mlu"),
        TORCH_FN(argmax_dim1_mlu));
}
    