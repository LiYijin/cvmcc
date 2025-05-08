#pragma once
#include <cnrt.h>
#include <framework/core/queue.h>

void matrix_multiply_kernel(float* v1, float* v2, float* v3, int32_t v4);
void matmul_2_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matvec_mul_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void matrix_scalar_mul_kernel(float* v1, float v2, float* v3, int32_t v4);
void MatMul_3_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_4_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_5_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void tall_skinny_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void tensor_matrix_multiply_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8);
void MatMul_6_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_7_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void MatMul_8_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void symmetric_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4);
void relu_kernel(float* v1, float* v2, int32_t v3);
void leaky_relu_kernel(float* v1, float* v2, float v3, int32_t v4);
void tanh_kernel(float* v1, float* v2, int32_t v3);
void softmax_kernel_batch(float* v1, float* v2, int32_t v3, int32_t v4);
void gelu_kernel(float* v1, float* v2, int32_t v3);
void selu_forward_kernel(float* v1, float* v2, int32_t v3);
void hardsigmoid_kernel(float* v1, float* v2, int32_t v3);
void softplus_kernel(float* v1, float* v2, int32_t v3);
void elu_forward_kernel(float* v1, float* v2, float v3, int32_t v4);
void frobenius_norm_kernel(float* v1, float* v2, float v3, int32_t v4);
void l2_normalize_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void maxpool1d_cuda_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10);
void sum_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5);
void product_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6);
void new_gelu_kernel(float* v1, float* v2, int32_t v3);
void scan_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void cumprod_kernel(float* v1, float* v2, int64_t v3);
void reverse_cumsum_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void mse_kernel(float* v1, float* v2, float* v3, int32_t v4);
void cosine_similarity_loss_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void triplet_margin_loss_kernel(float* v1, float* v2, float* v3, float v4, float* v5, int32_t v6);

template<typename Func, typename... Args>
inline void LaunchMluKernel(Func kernel_func, const cnrtDim3_t& dim, Args... args) {
    static_assert(std::is_pointer_v<Func>, "Kernel function must be a pointer");
    static_assert(std::is_invocable_v<Func, Args...>, "Kernel function and arguments do not match");
    auto f = (const void *)kernel_func;
    cnrtFunctionType_t ktype = CNRT_FUNC_TYPE_BLOCK;
    void *args_array[] = {(void *)&args...};
    cnrtQueue_t queue = torch_mlu::getCurQueue();
    cnrtInvokeKernel(f, dim, ktype, args_array, 0, queue);
}