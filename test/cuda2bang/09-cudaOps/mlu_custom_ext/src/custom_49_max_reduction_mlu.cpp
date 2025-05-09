#include "custom_49_max_reduction_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor max_reduction_mlu(torch::Tensor x) {
    int dim = 1;
    const torch_mlu::mlu::MLUGuard device_guard(x.device());
    auto x_contiguous = torch_mlu::cnnl_contiguous(x);
    auto x_impl = getMluTensorImpl(x_contiguous);
    auto x_ptr = x_impl->mlu_data_ptr();
    
    auto sizes = x_contiguous.sizes();
    int dim_size = sizes[dim];
    int stride = 1;
    for (int i = dim + 1; i < sizes.size(); ++i) {
    stride *= sizes[i];
    }
    int num_elements = x_contiguous.numel() / dim_size;
    
    auto out_sizes = sizes.vec();
    out_sizes.erase(out_sizes.begin() + dim);
    auto out = at::empty(out_sizes, x_contiguous.options());
    
    const int block_size = 256;
    const int num_blocks = (num_elements + block_size - 1) / block_size;
    
    auto out_contiguous = torch_mlu::cnnl_contiguous(out);
    auto out_impl = getMluTensorImpl(out_contiguous);
    auto out_ptr = out_impl->mlu_data_ptr();
    int64_t blocks = x_contiguous.numel();
    LaunchMluKernel(max_reduction_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(x_ptr), reinterpret_cast<float*>(out_ptr), dim_size, stride, num_elements);
    
    return out;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("max_reduction_mlu(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::max_reduction_mlu"),
        TORCH_FN(max_reduction_mlu));
}
    