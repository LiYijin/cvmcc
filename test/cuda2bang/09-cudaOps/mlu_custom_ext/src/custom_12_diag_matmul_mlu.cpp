#include "custom_12_diag_matmul_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor diag_matmul_mlu(torch::Tensor diag, torch::Tensor mat) {
    const torch_mlu::mlu::MLUGuard device_guard(diag.device());
    auto diag_contiguous = torch_mlu::cnnl_contiguous(diag);
    auto diag_impl = getMluTensorImpl(diag_contiguous);
    auto diag_ptr = diag_impl->mlu_data_ptr();
    auto mat_contiguous = torch_mlu::cnnl_contiguous(mat);
    auto mat_impl = getMluTensorImpl(mat_contiguous);
    auto mat_ptr = mat_impl->mlu_data_ptr();
    
    const int N = diag_contiguous.size(0);
    const int M = mat_contiguous.size(1);
    
    auto out = at::zeros({N, M}, mat_contiguous.options());
    
    // const dim3 threads(16, 16);
    // const dim3 blocks((M + threads.x - 1) / threads.x,
    // (N + threads.y - 1) / threads.y);

    cnrtDim3_t blocks = {M, N, 1};
    
    auto out_contiguous = torch_mlu::cnnl_contiguous(out);
    auto out_impl = getMluTensorImpl(out_contiguous);
    auto out_ptr = out_impl->mlu_data_ptr();
    auto elem_num = diag_contiguous.numel();
    // int64_t blocks = (M * N + 31) / 32;
    LaunchMluKernel(diag_matmul_kernel, 
    blocks, 
    reinterpret_cast<float*>(diag_ptr),
    reinterpret_cast<float*>(mat_ptr),
    reinterpret_cast<float*>(out_ptr),
    N, M);
    
    return out;
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("diag_matmul_mlu(Tensor diag, Tensor mat) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::diag_matmul_mlu"),
        TORCH_FN(diag_matmul_mlu));
}
    