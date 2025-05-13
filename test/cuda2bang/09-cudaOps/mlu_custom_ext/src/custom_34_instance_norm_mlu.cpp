#include "custom_34_instance_norm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor instance_norm_mlu(
    torch::Tensor x, torch::Tensor gamma, torch::Tensor beta) {
    double epsilon = 1e-5;
    const torch_mlu::mlu::MLUGuard device_guard(x.device());
    auto x_contiguous = torch_mlu::cnnl_contiguous(x);
    auto x_impl = getMluTensorImpl(x_contiguous);
    auto x_ptr = x_impl->mlu_data_ptr();

    auto gamma_contiguous = torch_mlu::cnnl_contiguous(gamma);
    auto gamma_impl = getMluTensorImpl(gamma_contiguous);
    auto gamma_ptr = gamma_impl->mlu_data_ptr();

    auto beta_contiguous = torch_mlu::cnnl_contiguous(beta);
    auto beta_impl = getMluTensorImpl(beta_contiguous);
    auto beta_ptr = beta_impl->mlu_data_ptr();

    int N = x_contiguous.size(0);
    int C = x_contiguous.size(1);
    int H = x_contiguous.size(2);
    int W = x_contiguous.size(3);

    auto y = at::empty_like(x_contiguous);
    auto mean = at::empty({N, C}, x_contiguous.options());
    auto var = at::empty({N, C}, x_contiguous.options());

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
    int64_t blocks = (x_contiguous.numel() + block_size - 1) / block_size;
    LaunchMluKernel(compute_mean_var_kernel, 
    {N, C, 1}, 
    reinterpret_cast<float*>(x_ptr), 
    reinterpret_cast<float*>(mean_ptr), 
    reinterpret_cast<float*>(var_ptr), N, C, H, W);

    int total_elements = N * C * H * W;

    LaunchMluKernel(instance_norm_kernel, 
    {blocks, 1, 1}, 
    reinterpret_cast<float*>(x_ptr),
    reinterpret_cast<float*>(mean_ptr),
    reinterpret_cast<float*>(var_ptr),
    reinterpret_cast<float*>(gamma_ptr),
    reinterpret_cast<float*>(beta_ptr),
    reinterpret_cast<float*>(y_ptr),
    (float)epsilon,
    N, C, H, W);

    return y;
}

TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("instance_norm_mlu(Tensor x, Tensor gamma, Tensor beta) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::instance_norm_mlu"),
        TORCH_FN(instance_norm_mlu));
}