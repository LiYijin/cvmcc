#pragma once

#include <cmath>
#include <cnnl.h>
#include <functional>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <vector>

typedef float *d_ptr;
typedef float d_type;

namespace resnet {
typedef std::array<int, 4> shape4_t; // NCHW

inline static int shape4_size(const shape4_t &shape_) {
  return shape_[0] * shape_[1] * shape_[2] * shape_[3];
}

enum class LayerType {
  Conv2d,
  BatchNorm2d,
  InplaceRelu,
  Pool2d, // MaxPool, AvgPool
  Residual,
  Linear, // Fully Connected Layer
  Softmax,
  Split,
};

enum class PoolType { MAX, AVG };

class Layer {
public:
  Layer() {};
  virtual ~Layer() {};

  d_ptr GetInput() { return input; }
  d_ptr GetOutput() { return output; }
  LayerType GetLayerType() { return layerType; };

  virtual void InitFeatureShape() = 0;
  virtual void InitWeightsShape() = 0;
  virtual void Forward() = 0;

  shape4_t in_shape, out_shape, weights_shape, biases_shape;

  d_ptr input;
  d_ptr output;
  d_ptr weights;
  d_ptr biases;

  LayerType layerType;
};

class LayerGraph {
public:
  LayerGraph() {};
  void AddEdge(Layer *from, Layer *to);
  void TopoSort();

  std::vector<Layer *> layers_; // In reversed inverse-topological
  std::set<Layer *> layerCollection_;
  std::map<Layer *, std::vector<Layer *>> edgeGraph_, invEdgeGraph_;
};

class Conv2d : public Layer {
public:
  Conv2d(const int out_channels, const int kernel_size, bool bias = true,
         const int stride = 1, const int padding = 0, const int dilation = 1)
      : out_channels(out_channels), kernel_size(kernel_size), stride(stride),
        padding(padding), dilation(dilation), bias(bias) {
    layerType = LayerType::Conv2d;
    cnnlCreateTensorDescriptor(&input_desc);
    cnnlCreateTensorDescriptor(&output_desc);
    cnnlCreateTensorDescriptor(&weights_desc);
    cnnlCreateTensorDescriptor(&input_trans_desc);
    cnnlCreateTensorDescriptor(&output_trans_desc);
    cnnlCreateTensorDescriptor(&weights_trans_desc);
    cnnlCreateConvolutionDescriptor(&conv_desc);
    cnnlCreateTransposeDescriptor(&trans_in_desc);
    cnnlCreateTransposeDescriptor(&trans_out_desc);
    shape4_t perm_in = {0, 2, 3, 1}, perm_out = {0, 3, 1, 2};
    cnnlSetTransposeDescriptor(trans_in_desc, 4, perm_in.data());
    cnnlSetTransposeDescriptor(trans_out_desc, 4, perm_out.data());
    algo = CNNL_CONVOLUTION_FWD_ALGO_DIRECT;
  }

  ~Conv2d() {
    cnnlDestroyTensorDescriptor(input_desc);
    cnnlDestroyTensorDescriptor(output_desc);
    cnnlDestroyTensorDescriptor(weights_desc);
    cnnlDestroyTensorDescriptor(input_trans_desc);
    cnnlDestroyTensorDescriptor(output_trans_desc);
    cnnlDestroyTensorDescriptor(weights_trans_desc);
    cnnlDestroyConvolutionDescriptor(conv_desc);
    cnnlDestroyTransposeDescriptor(trans_in_desc);
    cnnlDestroyTransposeDescriptor(trans_out_desc);
    if (input_trans) {
      CNRT_CHECK(cnrtFree(input_trans));
    }
    if (filter_trans) {
      CNRT_CHECK(cnrtFree(filter_trans));
    }
    if (output_trans) {
      CNRT_CHECK(cnrtFree(output_trans));
    }
  }

  virtual void InitFeatureShape() override {
    out_shape[0] = in_shape[0];
    out_shape[1] = out_channels;
    out_shape[2] = (in_shape[2] + 2 * padding - kernel_size) / stride + 1;
    out_shape[3] = (in_shape[3] + 2 * padding - kernel_size) / stride + 1;

    cnnlSetTensorDescriptor(input_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4,
                            in_shape.data());
    cnnlSetTensorDescriptor(output_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4,
                            out_shape.data());
    shape4_t in_trans_shape = {in_shape[0], in_shape[2], in_shape[3],
                               in_shape[1]};
    shape4_t out_trans_shape = {out_shape[0], out_shape[2], out_shape[3],
                                out_shape[1]};
    cnnlSetTensorDescriptor(input_trans_desc, CNNL_LAYOUT_NHWC,
                            CNNL_DTYPE_FLOAT, 4, in_trans_shape.data());
    cnnlSetTensorDescriptor(output_trans_desc, CNNL_LAYOUT_NHWC,
                            CNNL_DTYPE_FLOAT, 4, out_trans_shape.data());
    CNRT_CHECK(cnrtMalloc((void **)&input_trans,
                          shape4_size(in_shape) * sizeof(float)));
    CNRT_CHECK(cnrtMalloc((void **)&output_trans,
                          shape4_size(out_shape) * sizeof(float)));
  }
  virtual void InitWeightsShape() override {
    weights_shape[0] = out_channels;
    weights_shape[1] = in_shape[1];
    weights_shape[2] = kernel_size;
    weights_shape[3] = kernel_size;

    if (bias) {
      biases_shape[0] = 1;
      biases_shape[1] = out_channels;
      biases_shape[2] = 1;
      biases_shape[3] = 1;
    } else {
      biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
    }

    cnnlSetTensorDescriptor(weights_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4,
                            weights_shape.data());
    shape4_t weights_trans_shape = {out_channels, kernel_size, kernel_size,
                                    in_shape[1]};
    cnnlSetTensorDescriptor(weights_trans_desc, CNNL_LAYOUT_NHWC,
                            CNNL_DTYPE_FLOAT, 4, weights_trans_shape.data());
    CNRT_CHECK(cnrtMalloc((void **)&filter_trans,
                          shape4_size(weights_shape) * sizeof(float)));

    int paddings[4] = {padding, padding, padding, padding};
    int strides[2] = {stride, stride};
    int dilations[2] = {1, 1};
    int group_count = 1;
    cnnlSetConvolutionDescriptor(conv_desc, 4, paddings, strides, dilations,
                                 group_count, CNNL_DTYPE_FLOAT);
    cnnlSetConvolutionDescriptorAlgoSearchMode(
        conv_desc, CNNL_CONVOLUTION_FWD_ALGO_SEARCH_FAST);
  }
  virtual void Forward() override;

private:
  int out_channels;
  int kernel_size;
  int stride;
  int padding;
  int dilation;
  bool bias;
  cnnlTensorDescriptor_t input_desc, output_desc, weights_desc;
  cnnlTensorDescriptor_t input_trans_desc, output_trans_desc,
      weights_trans_desc;
  cnnlConvolutionDescriptor_t conv_desc;
  cnnlConvolutionForwardAlgo_t algo;
  cnnlTransposeDescriptor_t trans_in_desc, trans_out_desc;
  float *input_trans{nullptr}, *filter_trans{nullptr}, *output_trans{nullptr};
  bool init = false;
};

class BatchNorm2d : public Layer {
  // torch.nn.BatchNorm2d(num_features, eps=1e-05, momentum=0.1, affine=True,
  // track_running_stats=True, device=None, dtype=None)
public:
  BatchNorm2d(bool zeroInitWeight = false, const double eps = 1E-5,
              const double momentum = 0.1)
      : eps(eps), momentum(momentum), zeroInitWeight(zeroInitWeight) {
    layerType = LayerType::BatchNorm2d;
  }
  ~BatchNorm2d() {}

  virtual void InitFeatureShape() override { out_shape = in_shape; }
  virtual void InitWeightsShape() override {
    // Number of Features is equal to C from an expected input of size (N, C, H,
    // W)
    weights_shape[0] = 1;
    weights_shape[1] = in_shape[1];
    weights_shape[2] = 1;
    weights_shape[3] = 1;

    biases_shape[0] = 1;
    biases_shape[1] = in_shape[1];
    biases_shape[2] = 1;
    biases_shape[3] = 1;
  }
  virtual void Forward() override;

private:
  double eps;
  double momentum;
  bool zeroInitWeight;
};

class InplaceRelu : public Layer {
public:
  // Relu(x) = max(0, x)
  InplaceRelu() { layerType = LayerType::InplaceRelu; }
  ~InplaceRelu() {}

  virtual void InitFeatureShape() override { out_shape = in_shape; }
  virtual void InitWeightsShape() override {
    weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] =
        0;
    biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
  }
  virtual void Forward() override;
};

class Pool2d : public Layer {
public:
  Pool2d(const int kernel_size, const int padding, const int stride,
         PoolType MODE)
      : kernel_size(kernel_size), padding(padding), stride(stride), MODE(MODE) {
    layerType = LayerType::Pool2d;
    cnnlCreateTensorDescriptor(&input_desc);
    cnnlCreateTensorDescriptor(&output_desc);
    cnnlCreatePoolingDescriptor(&pool_desc);
    pool_mode = MODE == PoolType::MAX
                    ? CNNL_POOLING_MAX
                    : CNNL_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING;
    cnnlSetPooling2dDescriptor_v2(
        pool_desc, pool_mode, CNNL_NOT_PROPAGATE_NAN, kernel_size, kernel_size,
        padding, padding, padding, padding, stride, stride, 1, 1, false);
  }
  ~Pool2d() {
    cnnlDestroyTensorDescriptor(input_desc);
    cnnlDestroyTensorDescriptor(output_desc);
    if (extra_input) {
      CNRT_CHECK(cnrtFree(extra_input));
    }
  }

  virtual void InitFeatureShape() override {
    out_shape[0] = in_shape[0];
    out_shape[1] = in_shape[1];
    out_shape[2] = (in_shape[2] + 2 * padding - kernel_size) / stride + 1;
    out_shape[3] = (in_shape[3] + 2 * padding - kernel_size) / stride + 1;

    cnnlSetTensorDescriptor(input_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4,
                            in_shape.data());
    cnnlSetTensorDescriptor(output_desc, CNNL_LAYOUT_NCHW, CNNL_DTYPE_FLOAT, 4,
                            out_shape.data());
  }
  virtual void InitWeightsShape() override {
    weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] =
        0;
    biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
  }
  virtual void Forward() override;

private:
  int kernel_size;
  int padding;
  int stride;
  PoolType MODE;
  cnnlTensorDescriptor_t input_desc, output_desc;
  cnnlPoolingDescriptor_t pool_desc;
  cnnlPoolingMode_t pool_mode;
  void *extra_input{nullptr};
  bool init = false;
};

class Residual : public Layer {
  // Just an 'add' in the end of BasicBlock (out += identity)
public:
  Residual(Layer *src0 = nullptr, Layer *src1 = nullptr)
      : src0(src0), src1(src1) {
    layerType = LayerType::Residual;
  }
  ~Residual() {}

  virtual void InitFeatureShape() override { out_shape = in_shape; }
  virtual void InitWeightsShape() override {
    weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] =
        0;
    biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
  }
  virtual void Forward() override;

  Layer *src0{nullptr};
  Layer *src1{nullptr};
};

class Linear : public Layer {
  // torch.nn.functional.linear(input, weight, bias=None)
  // Applies a linear transformation to the incoming data: y = x * A^T + b
public:
  Linear(const int output_features, bool bias = true)
      : output_features(output_features), bias(bias) {
    layerType = LayerType::Linear;
    cnnlCreateTensorDescriptor(&input_desc);
    cnnlCreateTensorDescriptor(&output_desc);
    cnnlCreateTensorDescriptor(&weights_desc);
    cnnlMatMulDescCreate(&matmul_desc);
    cnnlMatMulAlgoCreate(&algo);
  }
  ~Linear() {
    cnnlDestroyTensorDescriptor(input_desc);
    cnnlDestroyTensorDescriptor(output_desc);
    cnnlDestroyTensorDescriptor(weights_desc);
    cnnlMatMulDescDestroy(matmul_desc);
    cnnlMatMulAlgoDestroy(algo);
  }

  virtual void InitFeatureShape() override {
    shape4_t old_in_shape(in_shape);
    in_shape[0] = old_in_shape[0];
    in_shape[1] = old_in_shape[1] * old_in_shape[2] * old_in_shape[3];
    in_shape[2] = 1;
    in_shape[3] = 1;

    out_shape[0] = in_shape[0];
    out_shape[1] = output_features;
    out_shape[2] = 1;
    out_shape[3] = 1;

    cnnlSetTensorDescriptor(input_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2,
                            in_shape.data());
    cnnlSetTensorDescriptor(output_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2,
                            out_shape.data());
  }
  virtual void InitWeightsShape() override {
    input_features = in_shape[1];
    weights_shape[0] = input_features;
    weights_shape[1] = output_features;
    weights_shape[2] = 1;
    weights_shape[3] = 1;

    biases_shape[0] = 1;
    biases_shape[1] = output_features;
    biases_shape[2] = 1;
    biases_shape[3] = 1;

    cnnlSetTensorDescriptor(weights_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT,
                            2, weights_shape.data());
  }
  virtual void Forward() override;

private:
  int input_features = 0;
  int output_features;
  bool bias;
  cnnlTensorDescriptor_t input_desc, output_desc, weights_desc;
  cnnlMatMulDescriptor_t matmul_desc;
  cnnlMatMulAlgo_t algo;
  bool init = false;
};

class Softmax : public Layer {
public:
  Softmax() {
    layerType = LayerType::Softmax;
    cnnlCreateTensorDescriptor(&input_desc);
  }
  ~Softmax() { cnnlDestroyTensorDescriptor(input_desc); }

  virtual void InitFeatureShape() override {
    out_shape = in_shape;
    int input_shape[3] = {1, 1, in_shape[1]};
    cnnlSetTensorDescriptor(input_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 3,
                            input_shape);
  }
  virtual void InitWeightsShape() override {
    weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] =
        0;
    biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
  }

  virtual void Forward() override;

private:
  cnnlTensorDescriptor_t input_desc;
};

class Split : public Layer {
public:
  Split(Layer *outputLayer1, Layer *outputLayer2)
      : outputLayer1(outputLayer1), outputLayer2(outputLayer2) {
    layerType = LayerType::Split;
  }

  ~Split() {}

  virtual void InitFeatureShape() override { out_shape = in_shape; }
  virtual void InitWeightsShape() override {
    weights_shape[0] = weights_shape[1] = weights_shape[2] = weights_shape[3] =
        0;
    biases_shape[0] = biases_shape[1] = biases_shape[2] = biases_shape[3] = 0;
  }
  virtual void Forward() override;

private:
  Layer *outputLayer1{nullptr};
  Layer *outputLayer2{nullptr};
};
} // namespace resnet