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
void frobenius_norm_kernel(float* v1, float* v2, int32_t v3);
void l2_normalize_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void maxpool1d_cuda_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10);
void sum_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5);
void product_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6);
void new_gelu_kernel(float* v1, float* v2, int32_t v3);
void scan_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void cumprod_kernel(float* v1, float* v2, int32_t v3);
void reverse_cumsum_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void mse_kernel(float* v1, float* v2, float* v3, int32_t v4);
void cosine_similarity_loss_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void triplet_margin_loss_kernel(float* v1, float* v2, float* v3, float v4, float* v5, int32_t v6);
void batched_matrix_multiply_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7);
void tensor_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7);
void diag_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void triu_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4);
void lower_triangular_matmul_kernel(float* v1, float* v2, float* v3, int32_t v4);
void sigmoid_kernel(float* v1, float* v2, int32_t v3);
void log_softmax_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void swish_kernel(float* v1, float* v2, int32_t v3);
void softsign_kernel(float* v1, float* v2, int32_t v3);
void hardtanh_kernel(float* v1, float* v2, int32_t v3, float v4, float v5);
void batch_norm_kernel(float* v1, float* v2, float* v3, float* v4, float* v5, float* v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, float v11);
void compute_mean_var_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7);
void instance_norm_kernel(float* v1, float* v2, float* v3, float* v4, float* v5, float* v6, float v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11);
void rms_norm_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, float v7);
void square_sum_kernel(float* v1, float* v2, int32_t v3);
void l1_norm_kernel(float* v1, float* v2, int32_t v3, int32_t v4);
void compute_mean_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6);
void compute_inv_var_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7);
void layer_norm_kernel(float* v1, float* v2, float* v3, float* v4, float* v5, float* v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10);
void max_pool2d_cuda_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12);
void maxpool3d_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14);
void avg_pool2d_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11);
void mean_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5);
void max_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5);
void argmax_dim1_kernel(float* v1, int32_t* v2, int32_t v3, int32_t v4, int32_t v5);
void argmin_dim1_kernel(float* v1, int32_t* v2, int32_t v3, int32_t v4, int32_t v5);
void min_reduction_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6);
void conv_std_3d_sq_inp_sq_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21);
void conv_std_3d_asymm_inp_asymm_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21, int32_t v22, int32_t v23, int32_t v24, int32_t v25, int32_t v26);
void conv_transposed_2d_asymm_inp_asymm_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21);
void conv_transposed_2d_asymm_inp_asymm_padded_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16);
void masked_cumsum_kernel(float* v1, int8_t* v2, float* v3, int32_t v4, int32_t v5);
void cross_entropy_kernel(float* v1, int32_t* v2, float* v3, int32_t v4, int32_t v5);
void smooth_l1_loss_kernel_launcher(float* v1, float* v2, float* v3, int32_t v4);
void kl_div_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5);
void avg_pool1d_kernel(float *v1, float *v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9);
void avg_pool3d_forward_kernel(float* v1, float* v2, int32_t v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13);
void group_norm_kernel(float* v1, float* v2, float* v3, float* v4, float* v5, float* v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, float v12);
void compute_mean_var_kernel_(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8);
void conv_std_2d_asymm_inp_sq_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16);
void conv_std_2d_asymm_inp_asymm_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17);
void conv_std_2d_sq_inp_asymm_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17);
void conv_transposed_2d_sq_inp_sq_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21);
void conv_transposed_2d_asymm_inp_sq_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21);
void conv_std_2d_sq_inp_sq_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17);
void conv_transposed_2d_sq_inp_asymm_kernel(float* v1, float* v2, float* v3, int32_t v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11, int32_t v12, int32_t v13, int32_t v14, int32_t v15, int32_t v16, int32_t v17, int32_t v18, int32_t v19, int32_t v20, int32_t v21);
void conv_pointwise_2d_kernel(float* v1, float* v2, float* v3, float* v4, int32_t v5, int32_t v6, int32_t v7, int32_t v8, int32_t v9);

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
