#pragma once
#include <cnrt.h>
#include <framework/core/queue.h>

// Auto-generated declarations
void frobenius_norm_kernel_entry(float* v1, float* v2, float v3, int32_t v4, int elem_num);
void elu_forward_kernel_entry(float* v1, float* v2, float v3, int32_t v4, int elem_num);
void softmax_kernel_batch_entry(float* v1, float* v2, int32_t v3, int32_t v4, int elem_num);
void maxpool1d_cuda_kernel_entry(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int elem_num);
void batch_norm_kernel_entry(float* v1, float* v2, float* v3, float* v4, float* v5, float* v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, float v11, int elem_num);
void l2_normalize_kernel_entry(float* v1, float* v2, int32_t v3, int32_t v4, int elem_num);
void hardsigmoid_kernel_entry(float* v1, float* v2, int32_t v3, int elem_num);
void matvec_mul_kernel_entry(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int elem_num);
void tall_skinny_matmul_kernel_entry(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int elem_num);
void gelu_kernel_entry(float* v1, float* v2, int32_t v3, int elem_num);
void cosine_similarity_loss_kernel_entry(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int elem_num);
void new_gelu_kernel_entry(float* v1, float* v2, int32_t v3, int elem_num);
void matrix_multiply_kernel_entry(float* v1, float* v2, float* v3, int32_t v4, int elem_num);
void triplet_margin_loss_kernel_entry(float* v1, float* v2, float* v3, float v4, float* v5, int32_t v6, int elem_num);

void matmul_2_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matrix_scalar_mul_kernel(float* v1, float v2, float* v3, int32_t v4);
void MatMul_3_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_4_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_5_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void tensor_matrix_multiply_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8);
void MatMul_6_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void matmul_7_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void MatMul_8_Kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6);
void symmetric_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4);
void relu_kernel(float* v1, float* v2, int32_t v3);
void leaky_relu_kernel(float* v1, float* v2, float v3, int32_t v4);
void tanh_kernel(float* v1, float* v2, int32_t v3);
void selu_forward_kernel(float* v1, float* v2, int32_t v3);
void softplus_kernel(float* v1, float* v2, int32_t v3);
void sum_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5);
void product_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6);
void scan_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void cumprod_kernel(float* v1, float* v2, int64_t v3);
void reverse_cumsum_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void mse_kernel(float* v1, float* v2, float* v3, int32_t v4);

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