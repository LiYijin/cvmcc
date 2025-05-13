#include "custom_3_batched_matmul_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor batched_matmul_mlu(torch::Tensor A, torch::Tensor B) {
    const torch_mlu::mlu::MLUGuard device_guard(A.device());
    auto A_contiguous = torch_mlu::cnnl_contiguous(A);
    auto A_impl = getMluTensorImpl(A_contiguous);
    auto A_ptr = A_impl->mlu_data_ptr();
    auto B_contiguous = torch_mlu::cnnl_contiguous(B);
    auto B_impl = getMluTensorImpl(B_contiguous);
    auto B_ptr = B_impl->mlu_data_ptr();
    
    // Get dimensions
    int batch_size = A_contiguous.size(0);
    int M = A_contiguous.size(1);
    int K = A_contiguous.size(2);
    int N = B_contiguous.size(2);
    
    auto options = at::TensorOptions().dtype(A_contiguous.dtype()).device(A_contiguous.device());
    at::Tensor C = at::zeros({batch_size, M, N}, options);
    
    auto C_contiguous = torch_mlu::cnnl_contiguous(C);
    auto C_impl = getMluTensorImpl(C_contiguous);
    auto C_ptr = C_impl->mlu_data_ptr();
    cnrtDim3_t blocks{N, M, batch_size};
    LaunchMluKernel(batched_matrix_multiply_kernel, 
    blocks, 
    reinterpret_cast<float*>(A_ptr),
    reinterpret_cast<float*>(B_ptr),
    reinterpret_cast<float*>(C_ptr),
    batch_size, M, K, N);
    
    return C;
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("batched_matmul_mlu(Tensor A, Tensor B) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::batched_matmul_mlu"),
        TORCH_FN(batched_matmul_mlu));
}
    