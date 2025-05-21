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
    cnnlDestroy(handle_);
    if (workspace_ != nullptr) {
      cnrtFree(workspace_);
    }
  }

  void AllocateWorkspace(size_t size) {
    if (workspace_size_ < size) {
      if (workspace_ != nullptr)
        cnrtFree(workspace_);
      workspace_size_ = size;
      cnrtMalloc(&workspace_, workspace_size_);
    }
  }
  cnnlHandle_t handle_;

  size_t workspace_size_ = 0;
  void *workspace_ = nullptr;

private:
  CnnlWrapper() {
    cnnlCreate(&handle_);
    cnnlSetQueue(handle_, nullptr);
  }
};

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
void Conv2d::Forward() {
  auto &cnnl = CnnlWrapper::GetInstance();
  static bool init = [&] {
    // workspace
    size_t workspace_size = 0;
    cnnlGetTransposeWorkspaceSize(cnnl.handle_, input_desc, trans_in_desc,
                                  &workspace_size);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    cnnlGetTransposeWorkspaceSize(cnnl.handle_, output_desc, trans_out_desc,
                                  &workspace_size);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    cnnlGetTransposeWorkspaceSize(cnnl.handle_, weights_desc, trans_in_desc,
                                  &workspace_size);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    cnnlGetConvolutionForwardWorkspaceSize(
        cnnl.handle_, input_trans_desc, weights_trans_desc, output_trans_desc,
        nullptr, conv_desc, algo, &workspace_size);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    // algo
    int requested_algo_count = 1, returned_algo_count = 0;
    cnnlConvolutionFwdAlgoPerf_t perf_results;
    cnnlFindConvolutionForwardAlgorithm(
        cnnl.handle_, conv_desc, CNNL_NO_QUANTIZE, nullptr, input_trans_desc,
        input_trans, weights_trans_desc, filter_trans, nullptr, nullptr,
        nullptr, output_trans_desc, output_trans, requested_algo_count,
        &returned_algo_count, &perf_results, cnnl.workspace_,
        cnnl.workspace_size_);
    algo = perf_results.algo;
    // transpose weight
    cnnlTranspose_v2(cnnl.handle_, trans_in_desc, weights_desc, weights,
                     weights_trans_desc, filter_trans, cnnl.workspace_,
                     cnnl.workspace_size_);
    return true;
  }();

  cnnlTranspose_v2(cnnl.handle_, trans_in_desc, input_desc, input,
                   input_trans_desc, input_trans, cnnl.workspace_,
                   cnnl.workspace_size_);
  cnnlConvolutionForward(
      cnnl.handle_, conv_desc, algo, nullptr, input_trans_desc, input_trans,
      weights_trans_desc, filter_trans, nullptr, nullptr, cnnl.workspace_,
      cnnl.workspace_size_, nullptr, output_trans_desc, output_trans);
  cnnlTranspose_v2(cnnl.handle_, trans_out_desc, output_trans_desc,
                   output_trans, output_desc, output, cnnl.workspace_,
                   cnnl.workspace_size_);
}

void BatchNorm2d::Forward() {
  int C = in_shape[1], H = in_shape[2], W = in_shape[3];
  int image_size = H * W;
  void *args[] = {&this->output, &this->input, &this->weights,
                  &this->biases, &C,           &image_size};

  unsigned block_size = 1024;
  unsigned n_tasks = (C * image_size + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(
      cnrtInvokeKernel((void *)&batchnorm, dim, func_type, args, 0, nullptr));
}

void InplaceRelu::Forward() {
  int elem_num = shape4_size(out_shape);
  void *args[] = {&this->output, &this->input, &elem_num};

  unsigned block_size = 1024;
  unsigned n_tasks = (elem_num + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&relu, dim, func_type, args, 0, nullptr));
}

void Pool2d::Forward() {
  auto &cnnl = CnnlWrapper::GetInstance();
  static bool init = [&] {
    // workspace
    size_t workspace_size = 0;
    cnnlGetPoolingWorkspaceSize(cnnl.handle_, pool_mode, out_shape[3],
                                out_shape[2], &workspace_size);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    // extra input
    size_t extra_input_size = 0;
    void *extra_input = nullptr, *extra_input_host = nullptr;
    cnnlGetPoolingExtraInputSize(cnnl.handle_, pool_mode, out_shape[3],
                                 out_shape[2], &extra_input_size);
    if (extra_input_size > 0) {
      std::vector<uint8_t> extra_input_host(extra_input_size);
      CNRT_CHECK(cnrtMalloc(&extra_input, extra_input_size));
      cnnlInitPoolingExtraInput(cnnl.handle_, pool_desc, input_desc,
                                output_desc, extra_input_host.data());
      cnrtMemcpy(extra_input, extra_input_host.data(), extra_input_size,
                 cnrtMemcpyHostToDev);
    }
    return true;
  }();

  cnnlPoolingForward_v2(cnnl.handle_, pool_desc, nullptr, input_desc, input,
                        nullptr, extra_input, output_desc, output,
                        cnnl.workspace_, cnnl.workspace_size_);
}

void Residual::Forward() {
  int elem_num = shape4_size(out_shape);
  void *args[] = {&this->output, &this->src0->output, &this->src1->output,
                  &elem_num};

  unsigned block_size = 1024;
  unsigned n_tasks = (elem_num + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args, 0, nullptr));
}

void Linear::Forward() {
  // 1. Matmul
  auto &cnnl = CnnlWrapper::GetInstance();
  static bool init = [&] {
    // workspace and algo
    size_t workspace_size = 0;
    cnnlMatMulHeuristicResult_t heuristic_result;
    cnnlCreateMatMulHeuristicResult(&heuristic_result);
    int requested_algo_count = 1, return_algo_count = 0;
    cnnlGetMatMulAlgoHeuristic(cnnl.handle_, matmul_desc, input_desc,
                               weights_desc, output_desc, output_desc,
                               /*prefer*/ nullptr, requested_algo_count,
                               &heuristic_result, &return_algo_count);
    cnnlGetMatMulHeuristicResult(heuristic_result, algo, &workspace_size);
    cnnlDestroyMatMulHeuristicResult(heuristic_result);
    if (workspace_size > 0)
      cnnl.AllocateWorkspace(workspace_size);
    return true;
  }();

  const float alpha = 1.0f, beta = 0.0f;
  cnnlMatMul_v2(cnnl.handle_, matmul_desc, algo, &alpha, input_desc, input,
                weights_desc, weights, &beta, output_desc, output,
                cnnl.workspace_, cnnl.workspace_size_, output_desc, output);

  // 2. Add
  int N = out_shape[1];
  void *args[] = {&this->output, &this->output, &this->biases, &N};

  unsigned block_size = 1024;
  unsigned n_tasks = (N + block_size - 1) / block_size;
  cnrtDim3_t dim = {n_tasks, 1, 1};
  cnrtFunctionType_t func_type = CNRT_FUNC_TYPE_BLOCK;
  CNRT_CHECK(cnrtInvokeKernel((void *)&add, dim, func_type, args, 0, nullptr));
}

void Softmax::Forward() {
  auto &cnnl = CnnlWrapper::GetInstance();
  cnnlSoftmaxForward_v2(cnnl.handle_, CNNL_SOFTMAX_ACCURATE,
                        CNNL_SOFTMAX_MODE_LOW_DIMENSION, CNNL_COMPUTATION_FAST,
                        nullptr, input_desc, input, nullptr, input_desc,
                        output);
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