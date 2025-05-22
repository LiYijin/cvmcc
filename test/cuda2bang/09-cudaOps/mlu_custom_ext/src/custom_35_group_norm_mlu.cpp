#include "custom_35_group_norm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor group_norm_mlu(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta
) {
    float epsilon = 1e-5;
    const torch_mlu::mlu::MLUGuard device_guard(input.device());
    auto input_contiguous = torch_mlu::cnnl_contiguous(input);
    auto input_impl = getMluTensorImpl(input_contiguous);
    auto input_ptr = input_impl->mlu_data_ptr();

    auto gamma_contiguous = torch_mlu::cnnl_contiguous(gamma);
    auto gamma_impl = getMluTensorImpl(gamma_contiguous);
    auto gamma_ptr = gamma_impl->mlu_data_ptr();

    auto beta_contiguous = torch_mlu::cnnl_contiguous(beta);
    auto beta_impl = getMluTensorImpl(beta_contiguous);
    auto beta_ptr = beta_impl->mlu_data_ptr();

    int N = input_contiguous.size(0);
    int C = input_contiguous.size(1);
    int H = input_contiguous.size(2);
    int W = input_contiguous.size(3);

    auto y = at::empty_like(input_contiguous);
    auto mean = at::empty({N, C}, input_contiguous.options());
    auto var = at::empty({N, C}, input_contiguous.options());

    auto y_contiguous = torch_mlu::cnnl_contiguous(y);
    auto y_impl = getMluTensorImpl(y_contiguous);
    auto y_ptr = y_impl->mlu_data_ptr();

    auto mean_contiguous = torch_mlu::cnnl_contiguous(mean);
    auto mean_impl = getMluTensorImpl(mean_contiguous);
    auto mean_ptr = mean_impl->mlu_data_ptr();

    auto var_contiguous = torch_mlu::cnnl_contiguous(var);
    auto var_impl = getMluTensorImpl(var_contiguous);
    auto var_ptr = var_impl->mlu_data_ptr();
    const int block_size = 32;
    int64_t blocks = (input_contiguous.numel() + block_size - 1) / block_size;
    LaunchMluKernel(compute_mean_var_kernel, 
    {N, C, 1}, 
    reinterpret_cast<float*>(input_ptr), 
    reinterpret_cast<float*>(mean_ptr), 
    reinterpret_cast<float*>(var_ptr), N, C, H, W);

    int total_elements = N * C * H * W;
    int groups = C;

    LaunchMluKernel(group_norm_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(mean_ptr),
    reinterpret_cast<float*>(var_ptr),
    reinterpret_cast<float*>(gamma_ptr),
    reinterpret_cast<float*>(beta_ptr),
    reinterpret_cast<float*>(y_ptr),
    N, C, H, W, groups, epsilon);

    return y;
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("group_norm_mlu(Tensor input,Tensor gamma,Tensor beta) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::group_norm_mlu"),
        TORCH_FN(group_norm_mlu));
}
    