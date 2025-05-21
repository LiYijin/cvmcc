#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

#include "bang_op.h"
#include <cmath>
#include <cnnl.h>
#include <cnrt.h>

class CnnlWrapper {
public:
  static CnnlWrapper &GetInstance() {
    static CnnlWrapper instance;
    return instance;
  }
  CnnlWrapper(const CnnlWrapper &) = delete;
  CnnlWrapper &operator=(const CnnlWrapper &) = delete;

  ~CnnlWrapper() {
    cnnlDestroyMatMulHeuristicResult(heuristic_result_);
    cnnlMatMulAlgoDestroy(algo_);
    cnnlMatMulDescDestroy(matmul_desc_);
    for (int i = 0; i < 3; ++i)
      cnnlDestroyTensorDescriptor(tensor_desc_[i]);
    cnnlDestroy(handle_);
    if (workspace_ != nullptr) {
      cnrtFree(workspace_);
    }
  }

  void *GetWorkspace(size_t size) {
    if (workspace_size_ < size) {
      if (workspace_ != nullptr)
        cnrtFree(workspace_);
      workspace_size_ = size;
      cnrtMalloc(&workspace_, workspace_size_);
    }
    return workspace_;
  }

  cnnlHandle_t handle_;
  cnnlTensorDescriptor_t tensor_desc_[3];
  cnnlMatMulDescriptor_t matmul_desc_;
  cnnlMatMulAlgo_t algo_;
  cnnlMatMulHeuristicResult_t heuristic_result_;
  size_t workspace_size_ = 0;
  void *workspace_ = nullptr;

private:
  CnnlWrapper() {
    cnnlCreate(&handle_);
    cnnlSetQueue(handle_, nullptr);
    for (int i = 0; i < 3; ++i)
      cnnlCreateTensorDescriptor(&tensor_desc_[i]);
    cnnlMatMulDescCreate(&matmul_desc_);
    cnnlMatMulAlgoCreate(&algo_);
    cnnlCreateMatMulHeuristicResult(&heuristic_result_);
  }
};

// A: [B, M, K], B: [B, K, N], C: [B, M, N]
void cnnlBatchMat_v2(int B, int M, int N, int K, const float *a, const float *b,
                     float *c, bool trans_a = false, bool trans_b = false,
                     float scale = 1.0f, int lda = 0, int ldb = 0, int ldc = 0,
                     int stridea = 0, int strideb = 0, int stridec = 0) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;
  const float alpha = scale, beta = 0.0f;

  cnnlTensorDescriptor_t a_desc = wrapper.tensor_desc_[0];
  cnnlTensorDescriptor_t b_desc = wrapper.tensor_desc_[1];
  cnnlTensorDescriptor_t c_desc = wrapper.tensor_desc_[2];
  int a_dim[3] = {B, M, K}, b_dim[3] = {B, K, N}, c_dim[3] = {B, M, N};
  int a_stride[3] = {stridea ? stridea : M * K, lda ? lda : K, 1};
  int b_stride[3] = {strideb ? strideb : K * N, ldb ? ldb : N, 1};
  int c_stride[3] = {stridec ? stridec : M * N, ldc ? ldc : N, 1};
  if (trans_a)
    std::swap(a_stride[1], a_stride[2]);
  if (trans_b)
    std::swap(b_stride[1], b_stride[2]);
  cnnlSetTensorDescriptorEx(a_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3,
                            a_dim, a_stride);
  cnnlSetTensorDescriptorEx(b_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3,
                            b_dim, b_stride);
  cnnlSetTensorDescriptorEx(c_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3,
                            c_dim, c_stride);

  cnnlMatMulDescriptor_t matmul_desc = wrapper.matmul_desc_;
  int use_stride = 1;
  cnnlSetMatMulDescAttr(matmul_desc, CNNL_MATMUL_USE_STRIDE, &use_stride,
                        sizeof(use_stride));

  size_t workspace_size = 0;
  void *workspace = nullptr;
  cnnlMatMulAlgo_t algo = wrapper.algo_;
  cnnlMatMulHeuristicResult_t heuristic_result = wrapper.heuristic_result_;
  int requested_algo_count = 1, return_algo_count = 0;
  cnnlGetMatMulAlgoHeuristic(handle, matmul_desc, a_desc, b_desc, c_desc,
                             c_desc, /*prefer*/ nullptr, requested_algo_count,
                             &heuristic_result, &return_algo_count);
  cnnlGetMatMulHeuristicResult(heuristic_result, algo, &workspace_size);
  if (workspace_size > 0)
    workspace = wrapper.GetWorkspace(workspace_size);

  cnnlBatchMatMulBCast_v2(handle, matmul_desc, algo, &alpha, a_desc, a, b_desc,
                          b, &beta, c_desc, c, workspace, workspace_size);
}

// A: [M, K], B: [K, N], C: [M, N]
void cnnlMat_v2(int M, int N, int K, const float *a, const float *b, float *c,
                bool trans_a = false, bool trans_b = false) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;
  const float alpha = 1.0f, beta = 0.0f;

  cnnlTensorDescriptor_t a_desc = wrapper.tensor_desc_[0];
  cnnlTensorDescriptor_t b_desc = wrapper.tensor_desc_[1];
  cnnlTensorDescriptor_t c_desc = wrapper.tensor_desc_[2];
  int a_dim[2] = {M, K}, b_dim[2] = {K, N}, c_dim[2] = {M, N};
  if (trans_a)
    std::swap(a_dim[0], a_dim[1]);
  if (trans_b)
    std::swap(b_dim[0], b_dim[1]);
  cnnlSetTensorDescriptor(a_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2,
                          a_dim);
  cnnlSetTensorDescriptor(b_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2,
                          b_dim);
  cnnlSetTensorDescriptor(c_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2,
                          c_dim);

  cnnlMatMulDescriptor_t matmul_desc = wrapper.matmul_desc_;
  int transA = trans_a, transB = trans_b;
  cnnlSetMatMulDescAttr(matmul_desc, CNNL_MATMUL_DESC_TRANSA, &transA,
                        sizeof(transA));
  cnnlSetMatMulDescAttr(matmul_desc, CNNL_MATMUL_DESC_TRANSB, &transB,
                        sizeof(transB));

  size_t workspace_size = 0;
  void *workspace = nullptr;
  cnnlMatMulAlgo_t algo = wrapper.algo_;
  cnnlMatMulHeuristicResult_t heuristic_result = wrapper.heuristic_result_;
  int requested_algo_count = 1, return_algo_count = 0;
  cnnlGetMatMulAlgoHeuristic(handle, matmul_desc, a_desc, b_desc, c_desc,
                             c_desc, /*prefer*/ nullptr, requested_algo_count,
                             &heuristic_result, &return_algo_count);
  cnnlGetMatMulHeuristicResult(heuristic_result, algo, &workspace_size);
  if (workspace_size > 0)
    workspace = wrapper.GetWorkspace(workspace_size);

  cnnlMatMul_v2(handle, matmul_desc, algo, &alpha, a_desc, a, b_desc, b, &beta,
                c_desc, c, workspace, workspace_size, c_desc, c);
}

void cnnlSoftmax_v2(int rows, int cols, const float *x, float *y) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;

  cnnlTensorDescriptor_t desc = wrapper.tensor_desc_[0];
  int dim[3] = {1, rows, cols};
  cnnlSetTensorDescriptor(desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3, dim);
  cnnlSoftmaxForward_v2(
      handle, CNNL_SOFTMAX_ACCURATE, CNNL_SOFTMAX_MODE_LOW_DIMENSION,
      CNNL_COMPUTATION_HIGH_PRECISION, nullptr, desc, x, nullptr, desc, y);
}

void Attention::Initialize(AttentionParam param) {
  cnrtMalloc((void **)&d_query_buf_,
             sizeof(BertInput) * 3 + sizeof(BertAttrMask) * kHeadNum);

  d_key_buf_ = d_query_buf_ + sizeof(BertInput) / sizeof(float);
  d_value_buf_ = d_key_buf_ + sizeof(BertInput) / sizeof(float);
  d_qk_buf_ = d_value_buf_ + sizeof(BertInput) / sizeof(float);
  param_ = param;
}

void Attention::Solve() {
  const float scalar = 1 / sqrtf(kHeadSize * 1.0f);

  cnnlMat_v2(kSeqLength, kHiddenDim, kHiddenDim, param_.d_from_tensor,
             param_.d_self_attention.d_query_weight, d_query_buf_);
  cnnlMat_v2(kSeqLength, kHiddenDim, kHiddenDim, param_.d_from_tensor,
             param_.d_self_attention.d_key_weight, d_key_buf_);
  cnnlMat_v2(kSeqLength, kHiddenDim, kHiddenDim, param_.d_from_tensor,
             param_.d_self_attention.d_value_weight, d_value_buf_);

  void *k1_args_1[] = {&d_query_buf_, &param_.d_self_attention.d_query_bias,
                       &d_query_buf_};
  cnrtInvokeKernel(reinterpret_cast<const void *>(add_bias), {kSeqLength, 1, 1},
                   cnrtFuncTypeBlock, (void **)k1_args_1, 0, nullptr);
  void *k1_args_2[] = {&d_key_buf_, &param_.d_self_attention.d_key_bias,
                       &d_key_buf_};
  cnrtInvokeKernel(reinterpret_cast<const void *>(add_bias), {kSeqLength, 1, 1},
                   cnrtFuncTypeBlock, (void **)k1_args_2, 0, nullptr);
  void *k1_args_3[] = {&d_value_buf_, &param_.d_self_attention.d_value_bias,
                       &d_value_buf_};
  cnrtInvokeKernel(reinterpret_cast<const void *>(add_bias), {kSeqLength, 1, 1},
                   cnrtFuncTypeBlock, (void **)k1_args_3, 0, nullptr);

  // [kSeqLength, kHeadNum, kHeadSize] * [kSeqLength, kHeadNum, kHeadSize] ->
  // [kHeadNum, kSeqLength, kSeqLength]
  cnnlBatchMat_v2(kBatchSize * kHeadNum, kSeqLength, kSeqLength, kHeadSize,
                  d_query_buf_, d_key_buf_, d_qk_buf_,
                  /*trans_a*/ false, /*trans_b*/ true, /*scale*/ scalar,
                  kHiddenDim, kHiddenDim, kSeqLength, kHeadSize, kHeadSize,
                  kSeqLength * kSeqLength);

  cnnlSoftmax_v2(kBatchSize * kHeadNum * kSeqLength, kSeqLength, d_qk_buf_,
                 d_qk_buf_);

  // [kHeadNum, kSeqLength, kSeqLength] * [kSeqLength, kHeadNum, kHeadSize] ->
  // [kSeqLength, kHeadNum, kHeadSize]
  cnnlBatchMat_v2(kHeadNum, kSeqLength, kHeadSize, kSeqLength, d_qk_buf_,
                  d_value_buf_, param_.d_attr_out, false, false, 1.0f,
                  kSeqLength, kHiddenDim, kHiddenDim, kSeqLength * kSeqLength,
                  kHeadSize, kHeadSize);
}

void Attention::Finalize() { cnrtFree(d_query_buf_); }

Bert::Bert(float *src_model) {
  cnrtMalloc((void **)&param_.d_from_tensor, sizeof(BertInput));
  param_.d_transformer_out = param_.d_from_tensor;

  size_t model_size =
      sizeof(BertAttrMask) + sizeof(BertWeight) * 12 + sizeof(BertWordVec) * 13;
  cnrtMalloc((void **)&param_.d_attr_mask, model_size);
  cnrtMemcpy(param_.d_attr_mask, src_model, model_size, cnrtMemcpyHostToDev);

  param_.d_self_attention.d_query_weight =
      param_.d_attr_mask + sizeof(BertAttrMask) / sizeof(float);
  param_.d_self_attention.d_key_weight =
      param_.d_self_attention.d_query_weight +
      sizeof(BertWeight) / sizeof(float);
  param_.d_self_attention.d_value_weight =
      param_.d_self_attention.d_key_weight + sizeof(BertWeight) / sizeof(float);
  param_.d_self_attention.d_output_weight =
      param_.d_self_attention.d_value_weight +
      sizeof(BertWeight) / sizeof(float);
  param_.d_ffn.d_inter_weight = param_.d_self_attention.d_output_weight +
                                sizeof(BertWeight) / sizeof(float);
  param_.d_ffn.d_output_weight =
      param_.d_ffn.d_inter_weight +
      sizeof(BertWeight) * kHiddenSize / sizeof(float);
  param_.d_self_attention.d_query_bias =
      param_.d_ffn.d_output_weight +
      sizeof(BertWeight) * kHiddenSize / sizeof(float);
  param_.d_self_attention.d_key_bias = param_.d_self_attention.d_query_bias +
                                       sizeof(BertWordVec) / sizeof(float);
  param_.d_self_attention.d_value_bias =
      param_.d_self_attention.d_key_bias + sizeof(BertWordVec) / sizeof(float);
  param_.d_self_attention.d_output_bias = param_.d_self_attention.d_value_bias +
                                          sizeof(BertWordVec) / sizeof(float);
  param_.d_self_layernorm.d_gamma = param_.d_self_attention.d_output_bias +
                                    sizeof(BertWordVec) / sizeof(float);
  param_.d_self_layernorm.d_beta =
      param_.d_self_layernorm.d_gamma + sizeof(BertWordVec) / sizeof(float);
  param_.d_ffn.d_inter_bias =
      param_.d_self_layernorm.d_beta + sizeof(BertWordVec) / sizeof(float);
  param_.d_ffn.d_output_bias = param_.d_ffn.d_inter_bias + sizeof(BertWordVec) *
                                                               kHiddenSize /
                                                               sizeof(float);
  param_.d_ffn_layernorm.d_gamma =
      param_.d_ffn.d_output_bias + sizeof(BertWordVec) / sizeof(float);
  param_.d_ffn_layernorm.d_beta =
      param_.d_ffn_layernorm.d_gamma + sizeof(BertWordVec) / sizeof(float);

  cnrtMalloc((void **)&d_attr_out_buf_, sizeof(BertInput) * 6);
  d_attr_matmul_buf_ = d_attr_out_buf_ + sizeof(BertInput) / sizeof(float);
  d_inter_matmul_buf_ = d_attr_matmul_buf_ + sizeof(BertInput) / sizeof(float);

  attention_.Initialize({param_.d_from_tensor, param_.d_attr_mask,
                         d_attr_out_buf_, param_.d_self_attention});
}

bool Bert::Initialize(float *input) {
  cnrtMemcpy(param_.d_from_tensor, input, sizeof(BertInput),
             cnrtMemcpyHostToDev);
  return true;
}

void Bert::Solve() {
  for (int i = 0; i < kLayerNum; ++i) {
    attention_.Solve();

    cnnlMat_v2(kSeqLength, kHiddenDim, kHiddenDim, d_attr_out_buf_,
               param_.d_self_attention.d_output_weight, d_attr_matmul_buf_);
    void *add_bias_args[] = {&d_attr_matmul_buf_,
                             &param_.d_self_attention.d_output_bias,
                             &d_attr_matmul_buf_};
    cnrtInvokeKernel((const void *)add_bias, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, (void **)add_bias_args, 0, nullptr);

    void *add_input_args[] = {&d_attr_matmul_buf_, &param_.d_from_tensor};
    cnrtInvokeKernel((const void *)add_input, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, (void **)add_input_args, 0, nullptr);

    void *layernorm_args[] = {&d_attr_matmul_buf_,
                              &param_.d_self_layernorm.d_gamma,
                              &param_.d_self_layernorm.d_beta};
    cnrtInvokeKernel((const void *)layernorm, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, (void **)layernorm_args, 0, nullptr);

    cnnlMat_v2(kSeqLength, kHiddenSize * kHiddenDim, kHiddenDim,
               d_attr_matmul_buf_, param_.d_ffn.d_inter_weight,
               d_inter_matmul_buf_);
    void *add_bias_args_t1[] = {
        &d_inter_matmul_buf_, &param_.d_ffn.d_inter_bias, &d_inter_matmul_buf_};
    cnrtInvokeKernel((const void *)add_bias_large, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, add_bias_args_t1, 0, nullptr);

    void *act_args[] = {&d_inter_matmul_buf_};
    cnrtInvokeKernel((const void *)activate, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, act_args, 0, nullptr);

    cnnlMat_v2(kSeqLength, kHiddenDim, kHiddenSize * kHiddenDim,
               d_inter_matmul_buf_, param_.d_ffn.d_output_weight,
               param_.d_transformer_out);
    void *add_bias_args_t2[] = {&param_.d_transformer_out,
                                &param_.d_ffn.d_output_bias,
                                &param_.d_transformer_out};
    cnrtInvokeKernel((const void *)add_bias, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, add_bias_args_t2, 0, nullptr);

    void *add_input_args_t[] = {&param_.d_transformer_out, &d_attr_matmul_buf_};
    cnrtInvokeKernel((const void *)add_input, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, (void **)add_input_args_t, 0, nullptr);

    void *layernorm_args_t[] = {&param_.d_transformer_out,
                                &param_.d_ffn_layernorm.d_gamma,
                                &param_.d_ffn_layernorm.d_beta};

    cnrtInvokeKernel((const void *)layernorm, {kSeqLength, 1, 1},
                     cnrtFuncTypeBlock, layernorm_args_t, 0, nullptr);
  }
}

bool Bert::Fetch(float *output) {
  cnrtQueueSync(nullptr);
  cnrtMemcpy(output, param_.d_transformer_out, sizeof(BertInput),
             cnrtMemcpyDevToHost);
  return true;
}

void Bert::Finalize() {
  attention_.Finalize();
  cnrtFree(param_.d_from_tensor);
  cnrtFree(param_.d_attr_mask);
  cnrtFree(d_attr_out_buf_);
}

std::vector<float> ReadFloatFromFile(const std::string &path) {
  std::ifstream in_file(path);
  in_file.setf(std::ios::fixed, std::ios::floatfield);
  return std::vector<float>(std::istream_iterator<float>(in_file),
                            std::istream_iterator<float>());
}

int main() {
  auto model = ReadFloatFromFile("data/bert_model_params.txt");
  auto input = ReadFloatFromFile("data/bert_input_params.txt");
  auto expect_result = ReadFloatFromFile("data/bert_expect_results.txt");
  std::vector<float> output_result(expect_result.size());

  auto network = new Bert(model.data());

  network->Initialize(input.data());
  network->Solve();
  network->Fetch(output_result.data());

  double diff = 0;
  for (unsigned int i = 0; i < expect_result.size(); ++i) {
    diff += std::abs(output_result[i] - expect_result[i]);
  }
  double avg_diff = diff / expect_result.size();
  std::cout << "Average diff: " << avg_diff << std::endl;
  if (!(avg_diff < 1e-2)) {
    std::cout << "Result mismatch!" << std::endl;
    return 1;
  }

  int warmup = 10, repeat = 100;
  for (int i = 0; i < warmup; ++i) {
    network->Solve();
  }
  cnrtQueueSync(nullptr);
  auto start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < repeat; ++i) {
    network->Solve();
  }
  cnrtQueueSync(nullptr);
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> latency = end - start;
  std::cout << "Average time: " << latency.count() / repeat << " ms"
            << std::endl;
  network->Finalize();
  delete network;
  return 0;
}
