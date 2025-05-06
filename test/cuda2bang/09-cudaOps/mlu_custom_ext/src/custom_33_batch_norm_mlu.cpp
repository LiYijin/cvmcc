#include "custom_33_batch_norm_mlu.h"
#include "mlu/gen_kernels.h"
#include "ATen/Tensor.h"
#include "torch/library.h"
#include "torch/script.h"
#include "aten/utils/tensor_util.h"
#include "aten/utils/cnnl_util.h"
#include "framework/core/mlu_guard.h"

using namespace torch_mlu;

torch::Tensor batch_norm_mlu(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var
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
    auto running_mean_contiguous = torch_mlu::cnnl_contiguous(running_mean);
    auto running_mean_impl = getMluTensorImpl(running_mean_contiguous);
    auto running_mean_ptr = running_mean_impl->mlu_data_ptr();
    auto running_var_contiguous = torch_mlu::cnnl_contiguous(running_var);
    auto running_var_impl = getMluTensorImpl(running_var_contiguous);
    auto running_var_ptr = running_var_impl->mlu_data_ptr();
    
    auto output = at::zeros_like(input_contiguous);
    
    int batch_size = input_contiguous.size(0);
    int channels = input_contiguous.size(1);
    int height = input_contiguous.size(2);
    int width = input_contiguous.size(3);
    
    int size = batch_size * channels * height * width;
    const int threads = 256;
    const int blocks = (size + threads - 1) / threads;
    
    auto output_contiguous = torch_mlu::cnnl_contiguous(output);
    auto output_impl = getMluTensorImpl(output_contiguous);
    auto output_ptr = output_impl->mlu_data_ptr();
    auto elem_num = input_contiguous.numel();
    batch_norm_kernel_entry(
    reinterpret_cast<float*>(input_ptr),
    reinterpret_cast<float*>(gamma_ptr),
    reinterpret_cast<float*>(beta_ptr),
    reinterpret_cast<float*>(running_mean_ptr),
    reinterpret_cast<float*>(running_var_ptr),
    reinterpret_cast<float*>(output_ptr),
    batch_size,
    channels,
    height,
    width,
    epsilon
    , elem_num);
    
    return {output};
    
}


TORCH_LIBRARY_FRAGMENT(mlu_custom_ext, m) {
    m.def("batch_norm_mlu(Tensor input,Tensor gamma,Tensor beta,Tensor running_mean,Tensor running_var) -> Tensor");
}

TORCH_LIBRARY_IMPL(mlu_custom_ext, PrivateUse1, m) {
    m.impl(
        TORCH_SELECTIVE_NAME("mlu_custom_ext::batch_norm_mlu"),
        TORCH_FN(batch_norm_mlu));
}
    