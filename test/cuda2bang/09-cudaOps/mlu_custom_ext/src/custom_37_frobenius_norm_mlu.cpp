#include "custom_37_frobenius_norm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor frobenius_norm_mlu(torch::Tensor input) {
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();
    
    auto size = input_contiguous.numel();
    auto output = at::empty_like(input_contiguous);
    
    // auto partial_sums = at::empty({num_blocks}, input_contiguous.options());
    
    // auto partial_sums_contiguous = torch_mlu::cnnl_contiguous(partial_sums);
    // auto partial_sums_impl = getMluTensorImpl(partial_sums_contiguous);
    // auto partial_sums_ptr = partial_sums_impl->mlu_data_ptr();
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();

    int64_t blocks = (size + 255) / 256;
    LaunchMluKernel(square_sum_kernel, 
    {1, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(output_ptr),
    size);
   
    LaunchMluKernel(frobenius_norm_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(output_ptr),
    size);

    output[0][0][0][0] = input[0][0][0][0] / output[0][0][0][0];
    
    return output;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("frobenius_norm_mlu(Tensor input) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::frobenius_norm_mlu"),
        TORCH_FN(frobenius_norm_mlu));
}
    