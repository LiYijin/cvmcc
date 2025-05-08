#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>

#include <cnnl.h>
#include <cnrt.h>

#include "Layer.h"
#include "kernels.h"

using namespace resnet;

class CnnlWrapper {
public:
  static CnnlWrapper &GetInstance() {
    static CnnlWrapper instance;
    return instance;
  }
  CnnlWrapper(const CnnlWrapper &) = delete;
  CnnlWrapper &operator=(const CnnlWrapper &) = delete;

  ~CnnlWrapper() {
    cnnlDestroyTransposeDescriptor(trans_desc_);
    cnnlDestroyConvolutionDescriptor(conv_desc_);

    cnnlDestroyPoolingDescriptor(pool_desc_);

    cnnlDestroyMatMulHeuristicResult(heuristic_result_);
    cnnlMatMulAlgoDestroy(algo_);
    cnnlMatMulDescDestroy(matmul_desc_);

    for (auto &desc : tensor_desc_) {
      cnnlDestroyTensorDescriptor(desc);
    }
    cnnlDestroy(handle_);
    if (workspace_ != nullptr) {
      cnrtFree(workspace_);
    }
    if (temp_buffer_ != nullptr) {
      cnrtFree(temp_buffer_);
    }
    if (host_buffer_ != nullptr) {
      cnrtFreeHost(host_buffer_);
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

  void *GetTempBuffer(size_t size) {
    if (temp_buffer_size_ < size) {
      if (temp_buffer_ != nullptr)
        cnrtFree(temp_buffer_);
      temp_buffer_size_ = size;
      cnrtMalloc(&temp_buffer_, temp_buffer_size_);
    }
    return temp_buffer_;
  }

  void *GetHostBuffer(size_t size) {
    if (host_buffer_size_ < size) {
      if (host_buffer_ != nullptr)
        cnrtFreeHost(host_buffer_);
      host_buffer_size_ = size;
      cnrtHostMalloc(&host_buffer_, host_buffer_size_);
    }
    return host_buffer_;
  }

  cnnlHandle_t handle_;
  cnnlTensorDescriptor_t tensor_desc_[6];

  cnnlTransposeDescriptor_t trans_desc_;
  cnnlConvolutionDescriptor_t conv_desc_;

  cnnlPoolingDescriptor_t pool_desc_;

  cnnlMatMulDescriptor_t matmul_desc_;
  cnnlMatMulAlgo_t algo_;
  cnnlMatMulHeuristicResult_t heuristic_result_;

  size_t workspace_size_ = 0, temp_buffer_size_ = 0;
  void *workspace_ = nullptr, *temp_buffer_ = nullptr;
  size_t host_buffer_size_ = 0;
  void *host_buffer_ = nullptr;

private:
  CnnlWrapper() {
    cnnlCreate(&handle_);
    cnnlSetQueue(handle_, nullptr);
    for (auto &desc : tensor_desc_) {
      cnnlCreateTensorDescriptor(&desc);
    }

    cnnlCreateTransposeDescriptor(&trans_desc_);
    cnnlCreateConvolutionDescriptor(&conv_desc_);

    cnnlCreatePoolingDescriptor(&pool_desc_);

    cnnlMatMulDescCreate(&matmul_desc_);
    cnnlMatMulAlgoCreate(&algo_);
    cnnlCreateMatMulHeuristicResult(&heuristic_result_);
  }
};

// x: [N, Ci, Hi, Wi]
// w: [Co, Ci, Hk, Wk]
// y: [N, Co, Ho, Wo]
void conv2d_cnnl(float *y, const float *x, const float *w, int N, int Ci,
                 int Hi, int Wi, int Co, int Hk, int Wk, int Ho, int Wo,
                 int pad, int stride, int dilation) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;

  size_t x_size = N * Ci * Hi * Wi;
  size_t w_size = Co * Ci * Hk * Wk;
  size_t y_size = N * Co * Ho * Wo;
  void *temp_buffer =
      wrapper.GetTempBuffer((x_size + w_size + y_size) * sizeof(float));
  float *x_trans = static_cast<float *>(temp_buffer);
  float *w_trans = x_trans + x_size;
  float *y_trans = w_trans + w_size;

  auto x_desc = wrapper.tensor_desc_[0];
  auto w_desc = wrapper.tensor_desc_[1];
  auto y_desc = wrapper.tensor_desc_[2];
  auto x_trans_desc = wrapper.tensor_desc_[3];
  auto w_trans_desc = wrapper.tensor_desc_[4];
  auto y_trans_desc = wrapper.tensor_desc_[5];
  int dim_x[4] = {N, Ci, Hi, Wi}, dim_w[4] = {Co, Ci, Hk, Wk},
      dim_y[4] = {N, Co, Ho, Wo};
  int dim_x_trans[4] = {N, Hi, Wi, Ci}, dim_w_trans[4] = {Co, Hk, Wk, Ci},
      dim_y_trans[4] = {N, Ho, Wo, Co};
  cnnlSetTensorDescriptor(x_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, dim_x);
  cnnlSetTensorDescriptor(w_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, dim_w);
  cnnlSetTensorDescriptor(y_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, dim_y);
  cnnlSetTensorDescriptor(x_trans_desc, CNNL_LAYOUT_NHWC, CNNL_DTYPE_FLOAT, 4,
                          dim_x_trans);
  cnnlSetTensorDescriptor(w_trans_desc, CNNL_LAYOUT_NHWC, CNNL_DTYPE_FLOAT, 4,
                          dim_w_trans);
  cnnlSetTensorDescriptor(y_trans_desc, CNNL_LAYOUT_NHWC, CNNL_DTYPE_FLOAT, 4,
                          dim_y_trans);

  auto trans_desc = wrapper.trans_desc_;
  int perm_in[4] = {0, 2, 3, 1};
  cnnlSetTransposeDescriptor(trans_desc, 4, perm_in);
  {
    size_t workspace_size = 0;
    void *workspace = nullptr;
    cnnlGetTransposeWorkspaceSize(handle, x_desc, trans_desc, &workspace_size);
    if (workspace_size > 0) {
      workspace = wrapper.GetWorkspace(workspace_size);
    }
    cnnlTranspose_v2(handle, trans_desc, x_desc, x, x_trans_desc, x_trans,
                     workspace, workspace_size);
  }
  {
    size_t workspace_size = 0;
    void *workspace = nullptr;
    cnnlGetTransposeWorkspaceSize(handle, w_desc, trans_desc, &workspace_size);
    if (workspace_size > 0) {
      workspace = wrapper.GetWorkspace(workspace_size);
    }
    cnnlTranspose_v2(handle, trans_desc, w_desc, w, w_trans_desc, w_trans,
                     workspace, workspace_size);
  }

  int paddings[4] = {pad, pad, pad, pad};
  int strides[2] = {stride, stride};
  int dilations[2] = {dilation, dilation};
  int group_count = 1;
  auto conv_desc = wrapper.conv_desc_;
  cnnlSetConvolutionDescriptor(conv_desc, 4, paddings, strides, dilations,
                               group_count, CNNL_DTYPE_FLOAT);
  cnnlSetConvolutionDescriptorAlgoSearchMode(
      conv_desc, CNNL_CONVOLUTION_FWD_ALGO_SEARCH_FAST);
  {
    cnnlConvolutionForwardAlgo_t algo = CNNL_CONVOLUTION_FWD_ALGO_DIRECT;
    size_t workspace_size = 0;
    void *workspace = nullptr;
    cnnlGetConvolutionForwardWorkspaceSize(handle, x_trans_desc, w_trans_desc,
                                           y_trans_desc, nullptr, conv_desc,
                                           algo, &workspace_size);
    if (workspace_size > 0) {
      workspace = wrapper.GetWorkspace(workspace_size);
    }

    int requested_algo_count = 1, returned_algo_count = 0;
    cnnlConvolutionFwdAlgoPerf_t perf_results;
    cnnlFindConvolutionForwardAlgorithm(
        handle, conv_desc, CNNL_NO_QUANTIZE, nullptr, x_trans_desc, x_trans,
        w_trans_desc, w_trans, nullptr, nullptr, nullptr, y_trans_desc, y_trans,
        requested_algo_count, &returned_algo_count, &perf_results, workspace,
        workspace_size);
    algo = perf_results.algo;
    cnnlConvolutionForward(handle, conv_desc, algo, nullptr, x_trans_desc,
                           x_trans, w_trans_desc, w_trans, nullptr, nullptr,
                           workspace, workspace_size, nullptr, y_trans_desc,
                           y_trans);
  }
  int perm_out[4] = {0, 3, 1, 2};
  cnnlSetTransposeDescriptor(trans_desc, 4, perm_out);
  {
    size_t workspace_size = 0;
    void *workspace = nullptr;
    cnnlGetTransposeWorkspaceSize(handle, y_trans_desc, trans_desc,
                                  &workspace_size);
    if (workspace_size > 0) {
      workspace = wrapper.GetWorkspace(workspace_size);
    }
    cnnlTranspose_v2(handle, trans_desc, y_trans_desc, y_trans, y_desc, y,
                     workspace, workspace_size);
  }
}

// x: [N, C, Hi, Wi]
// y: [N, C, Ho, Wo]
void pool2d_cnnl(float *y, const float *x, int N, int C, int Hi, int Wi, int Ho,
                 int Wo, int mode, int kernel_size, int pad, int stride,
                 int dilation) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;

  auto x_desc = wrapper.tensor_desc_[0];
  auto y_desc = wrapper.tensor_desc_[1];
  int dim_x[4] = {N, C, Hi, Wi}, dim_y[4] = {N, C, Ho, Wo};
  cnnlSetTensorDescriptor(x_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, dim_x);
  cnnlSetTensorDescriptor(y_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4, dim_y);

  auto pool_desc = wrapper.pool_desc_;
  cnnlPoolingMode_t pool_mode =
      mode == 0 ? CNNL_POOLING_MAX : CNNL_POOLING_AVERAGE_COUNT_INCLUDE_PADDING;
  cnnlSetPooling2dDescriptor_v2(pool_desc, pool_mode, CNNL_NOT_PROPAGATE_NAN,
                                kernel_size, kernel_size, pad, pad, pad, pad,
                                stride, stride, dilation, dilation, false);

  size_t extra_input_size = 0;
  void *extra_input = nullptr, *extra_input_host = nullptr;
  cnnlGetPoolingExtraInputSize(handle, pool_mode, Wo, Ho, &extra_input_size);
  if (extra_input_size > 0) {
    extra_input_host = wrapper.GetHostBuffer(extra_input_size);
    extra_input = wrapper.GetTempBuffer(extra_input_size);
    cnnlInitPoolingExtraInput(handle, pool_desc, x_desc, y_desc,
                              extra_input_host);
    cnrtMemcpyAsync_V2(extra_input, extra_input_host, extra_input_size, nullptr,
                       cnrtMemcpyHostToDev);
  }
  size_t workspace_size = 0;
  void *workspace = nullptr;
  cnnlGetPoolingWorkspaceSize(handle, pool_mode, Wo, Ho, &workspace_size);
  if (workspace_size > 0) {
    workspace = wrapper.GetWorkspace(workspace_size);
  }
  cnnlPoolingForward_v2(handle, pool_desc, nullptr, x_desc, x, nullptr,
                        extra_input, y_desc, y, workspace, workspace_size);
}

// A: [M, K], B: [K, N], C: [M, N]
void matmul_cnnl(float *c, const float *a, const float *b, int M, int N, int K,
                 bool trans_a = false, bool trans_b = false) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;
  const float alpha = 1.0f, beta = 0.0f;

  auto a_desc = wrapper.tensor_desc_[0];
  auto b_desc = wrapper.tensor_desc_[1];
  auto c_desc = wrapper.tensor_desc_[2];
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

  auto matmul_desc = wrapper.matmul_desc_;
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

void softmax_cnnl(float *y, const float *x, int size) {
  auto &wrapper = CnnlWrapper::GetInstance();
  cnnlHandle_t handle = wrapper.handle_;

  auto desc_x = wrapper.tensor_desc_[0];
  int dim_x[3] = {1, 1, size};
  cnnlSetTensorDescriptor(desc_x, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3,
                          dim_x);

  cnnlSoftmaxAlgorithm_t algo_ = CNNL_SOFTMAX_ACCURATE;
  cnnlSoftmaxMode_t mode_ = CNNL_SOFTMAX_MODE_LOW_DIMENSION;
  cnnlComputationPreference_t pref_ = CNNL_COMPUTATION_HIGH_PRECISION;

  cnnlSoftmaxForward(handle, algo_, mode_, nullptr, desc_x, x, nullptr, desc_x,
                     y);
}

namespace resnet {
// LayerGraph
void LayerGraph::AddEdge(Layer *from, Layer *to) {
  layerCollection_.insert(from);
  layerCollection_.insert(to);
  edgeGraph_[from].emplace_back(to);
  invEdgeGraph_[to].emplace_back(from);
}
void LayerGraph::TopoSort() {
  assert(invEdgeGraph_.size() > 0);
  std::queue<Layer *> que;
  std::map<Layer *, int> indegrees;
  std::vector<Layer *>().swap(layers_); // clear layers_

  for (auto node : layerCollection_) {
    indegrees[node] = 0;
  }

  for (auto edgeSet : invEdgeGraph_) {
    for (auto node : edgeSet.second) {
      indegrees[node]++;
    }
  }

  for (auto node : layerCollection_) {
    if (indegrees[node] == 0) {
      que.push(node);
    }
  }

  while (!que.empty()) {
    Layer *srcNode = que.front();
    layers_.emplace_back(srcNode);
    que.pop();
    for (auto dstNode : invEdgeGraph_[srcNode]) {
      int ind = --indegrees[dstNode];
      if (ind == 0) {
        que.push(dstNode);
      }
    }
  }

  std::reverse(layers_.begin(), layers_.end());
}

// Layer
// Forward: Launch MLU kernel
void Conv2d::Forward() {
  int N = in_shape[0], Ci = in_shape[1], Hi = in_shape[2], Wi = in_shape[3];
  int Co = out_channels, Hk = kernel_size, Wk = kernel_size;
  int Ho = out_shape[2], Wo = out_shape[3];
  conv2d_cnnl(this->output, this->input, this->weights, N, Ci, Hi, Wi, Co, Hk,
              Wk, Ho, Wo, padding, stride, dilation);
}

void BatchNorm2d::Forward() {
  int C = in_shape[1], H = in_shape[2], W = in_shape[3];
  int image_size = H * W;
  void *args[] = {&this->output, &this->input, &this->weights,
                  &this->biases, &C,           &image_size};

  unsigned block_size = 256;
  unsigned n_tasks = (C * image_size + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(
      cnrtInvokeKernel((void *)&batchnorm, dim, func_type, args, 0, nullptr));
}

void InplaceRelu::Forward() {
  int elem_num = shape4_size(out_shape);
  void *args[] = {&this->output, &this->input, &elem_num};

  unsigned block_size = 256;
  unsigned n_tasks = (elem_num + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&relu, dim, func_type, args, 0, nullptr));
}

void Pool2d::Forward() {
  int N = in_shape[0], C = in_shape[1], Hi = in_shape[2], Wi = in_shape[3];
  int Ho = out_shape[2], Wo = out_shape[3];
  pool2d_cnnl(this->output, this->input, N, C, Hi, Wi, Ho, Wo,
              MODE == PoolType::MAX ? 0 : 1, kernel_size, padding, stride, 1);
}

void Residual::Forward() {
  int elem_num = shape4_size(out_shape);
  void *args[] = {&this->output, &this->src0->output, &this->src1->output,
                  &elem_num};

  unsigned block_size = 256;
  unsigned n_tasks = (elem_num + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args, 0, nullptr));
}

void Linear::Forward() {
  // 1. Matmul
  int M = out_shape[0];
  int K = in_shape[1];
  int N = out_shape[1];
  matmul_cnnl(this->output, this->input, this->weights, M, N, K, false, false);

  // 2. Add
  void *args[] = {&this->output, &this->output, &this->biases, &N};

  unsigned block_size = 256;
  unsigned n_tasks = (N + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args, 0, nullptr));
}

void Softmax::Forward() {
  softmax_cnnl(this->output, this->input, out_shape[1]);
}

void Split::Forward() {
  int elem_num = shape4_size(in_shape);

  CNRT_CHECK(cnrtMemcpyAsync_V2(this->outputLayer1->input, this->input,
                                elem_num * sizeof(d_type), nullptr,
                                cnrtMemcpyDevToDev));
  CNRT_CHECK(cnrtMemcpyAsync_V2(this->outputLayer2->input, this->input,
                                elem_num * sizeof(d_type), nullptr,
                                cnrtMemcpyDevToDev));
}
} // namespace resnet